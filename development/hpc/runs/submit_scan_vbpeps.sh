#!/bin/bash
# The vbPEPS from cheap to precise: per model the levels of development/scan_vbpeps/levels.csv, each with its own time evolution (two or three Δβ) and its own (χenv, χpeps), at the β of the comparison.
# MODELS=tfim_g4.5_D3 LEVELS="1 2 3" bash development/hpc/runs/submit_scan_vbpeps.sh; the results go to data/scan_vbpeps/<model>/results.csv. First DRY=true to see the jobs.
# The β of a level are divided over its number of parts (levels.csv, or PARTS for all levels): every part has its own PEPO job and its own vbPEPS job, which starts as soon as its PEPOs are there.
# β that are already in the PEPO file are not made again.
set -euo pipefail

# ---------------- settings ----------------
MODELS=${MODELS:-}                             # with their D_CE: tfim_g0 (exact) or <model>_D<D_CE>
LEVELS=${LEVELS:-}                             # empty: all levels of the model
BETAS=${BETAS:-compare}                        # other β (separated by _)
TOL=${TOL:-1e-6}                               # the gradient norm where the optimization stops (the tolerance of the gradient itself is a tenth of it)
DBETAS=${DBETAS:-}                             # empty: the Δβ of the level, otherwise only these (separated by _), for example to repeat a job that failed
ONLY_PARTS=${ONLY_PARTS:-}                     # empty: all parts, otherwise only these, for example "2"
PARTS=${PARTS:-}                               # empty: those of levels.csv
AFTER=${AFTER:-}                               # job ids (separated by :) that the PEPO jobs wait for
DRY=${DRY:-}                                   # true: only print the jobs
# ------------------------------------------

source development/hpc/runs/cores.sh
[ -n "$MODELS" ] || { echo 'Choose the models, for example MODELS=tfim_g4.5_D3'; exit 1; }
RUN=${RUN:-$(date +%Y%m%d_%H%M)}
k=0
submit() { if [ "$DRY" = true ]; then echo "qsub $*" >&2; echo "dry$k.x"; else qsub "$@"; fi; }
levels=$(tr -d '\r' < development/scan_vbpeps/levels.csv | grep -v '^#')
n=0; most=0
declare -A pepo_job pepo_parts
for m in $MODELS; do
    D_CE=${m##*_D}; [ "$D_CE" = "$m" ] && D_CE=2
    grep -q "^$m," <<< "$levels" || { echo "No levels for $m in development/scan_vbpeps/levels.csv"; exit 1; }
    for l in ${LEVELS:-$(awk -F, -v m="$m" '$1 == m { print $2 }' <<< "$levels")}; do
        IFS=, read -r _ _ pepo dbetas set hours parts <<< "$(grep "^$m,$l," <<< "$levels" || true)"
        [ -n "$set" ] || { echo "No level $l for $m"; exit 1; }
        [ -n "$DBETAS" ] && [ "$pepo" != exact ] && dbetas=$DBETAS
        cores=$(vbpeps_cores "$set" "$D_CE"); parts=${PARTS:-$parts}
        # the largest number of β in one part; the comparison has 12 β, and 13 for bh_b
        case $BETAS in compare) nb=12; [[ $m == bh_b* ]] && nb=13;; near) nb=14;; high) nb=2;; *) nb=$(tr '_' '\n' <<< "$BETAS" | grep -c .);; esac
        per_part=$(( (nb + parts - 1) / parts ))
        for db in ${dbetas//_/ } $([ "$pepo" = exact ] && echo exact || true); do
            key="$m $pepo $db"
            # the PEPO jobs of this method and Δβ, once, also when two levels use them
            if [ "$pepo" != exact ] && [ -z "${pepo_parts[$key]:-}" ]; then
                D=${pepo##*_D}; [ "$D" = "$pepo" ] && D=9
                c=$(pepo_cores "$D" "$per_part"); all=""
                pepo_hours=24; [ "$D" -ge 16 ] && pepo_hours=72
                # one thread per β, for at most 4 β at the same time; the other cores are for the memory
                threads=$(( per_part < 4 ? per_part : 4 ))
                for p in ${ONLY_PARTS:-$(seq "$parts")}; do
                    k=$((k + 1))
                    id=$(submit ${AFTER:+-W depend=afterok:$AFTER} -N "sv_pepo_${m}_${pepo}_${db}_p$p" -l nodes=1:ppn=$c -l walltime=$pepo_hours:00:00 \
                        -v "MODELS=$m,TRUNCATION=$pepo,DBETAS=$db,BETAS=$BETAS,BETAS_PART=${p}_$parts,ONLY_BETAS=true,CORES=$c,THREADS=$threads" development/hpc/runs/job_pepos.pbs)
                    pepo_job[$key $p]=${id%%.*}; all=${all:+$all:}${id%%.*}
                done
                pepo_parts[$key]=$parts; pepo_job[$key all]=$all
            fi
            for p in ${ONLY_PARTS:-$(seq "$parts")}; do
                dep=$AFTER; extra=""
                if [ "$pepo" != exact ]; then
                    # the same division: only the PEPO job with the same β
                    if [ "${pepo_parts[$key]}" = "$parts" ]; then dep=${pepo_job[$key $p]}; else dep=${pepo_job[$key all]}; fi
                    extra=",CE_PEPO_TRUNCATION=$pepo,CE_PEPO_DBETA=$db"
                fi
                # the two most precise levels: stop when f goes down by less than 1e-9 instead of 1e-8 in 5 iterations, with the boundary to 1e-7 instead of 1e-6
                [ "$l" -ge 6 ] && extra="$extra,CE_STALL_TOL=1e-9,CE_BOUNDARY_TOL=1e-7"
                # the budget leaves an hour for the compilation
                submit ${dep:+-W depend=afterok:$dep} -N "sv_${m}_l${l}_${db}_p$p" -l nodes=1:ppn=$cores -l walltime=$hours:00:00 \
                    -v "CE_TASK=scan_vbpeps,CE_MODEL=$m,CE_CASES=vbpeps_bp,CE_DIMS=$set,CE_BETAS=$BETAS,CE_BETAS_PART=${p}_$parts,CE_RUN=$RUN,CE_CORES=$cores,CE_BUDGET_S=$(( (hours - 1) * 3000 )),CE_MAX_OBS_FACTOR=4,CE_MAXITER=2000,CE_BOUNDARY_MAXITER=200,CE_OPTIMIZER_TOL=$TOL,CE_GRADIENT_TOL=$(awk -v t="$TOL" 'BEGIN { printf "%g", t / 10 }')$extra" \
                    development/hpc/runs/job_vbpeps.pbs > /dev/null
                n=$((n + 1)); most=$((most + hours * cores))
            done
        done
    done
done
echo "$([ "$DRY" = true ] && echo "Would submit" || echo Submitted) $n vbPEPS jobs and $k PEPO jobs of run $RUN, at most $most core hours for the vbPEPS (the cheap levels need much less). Follow with: squeue --me"
