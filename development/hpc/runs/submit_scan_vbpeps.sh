#!/bin/bash
# The vbPEPS from cheap to precise: per model the levels of development/scan_vbpeps/levels.csv, each with its own time evolution (three Δβ) and its own (χenv, χpeps), at the β of the comparison.
# MODELS=tfim_g4.5_D3 LEVELS="1 2 3" bash development/hpc/runs/submit_scan_vbpeps.sh; the results go to data/scan_vbpeps/<model>/results.csv. First DRY=true to see the jobs.
# A PEPO file that already has all β is not made again.
set -euo pipefail

# ---------------- settings ----------------
MODELS=${MODELS:-}                             # with their D_CE: tfim_g0 (exact) or <model>_D<D_CE>
LEVELS=${LEVELS:-}                             # empty: all levels of the model
BETAS=${BETAS:-compare}                        # other β (separated by _)
TOL=${TOL:-1e-6}                               # the gradient norm where the optimization stops (the tolerance of the gradient itself is a tenth of it)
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
declare -A pepo_job
for m in $MODELS; do
    D_CE=${m##*_D}; [ "$D_CE" = "$m" ] && D_CE=2
    grep -q "^$m," <<< "$levels" || { echo "No levels for $m in development/scan_vbpeps/levels.csv"; exit 1; }
    for l in ${LEVELS:-$(awk -F, -v m="$m" '$1 == m { print $2 }' <<< "$levels")}; do
        IFS=, read -r _ _ pepo dbetas set hours <<< "$(grep "^$m,$l," <<< "$levels" || true)"
        [ -n "$set" ] || { echo "No level $l for $m"; exit 1; }
        cores=$(vbpeps_cores "$set" "$D_CE")
        for db in ${dbetas//_/ } $([ "$pepo" = exact ] && echo exact || true); do
            dep=$AFTER; extra=""
            if [ "$pepo" != exact ]; then
                # one PEPO job per method and Δβ, also when two levels use it
                key="$m $pepo $db"
                if [ -z "${pepo_job[$key]:-}" ]; then
                    D=${pepo##*_D}; [ "$D" = "$pepo" ] && D=9
                    c=$(pepo_cores "$D"); k=$((k + 1))
                    id=$(submit ${AFTER:+-W depend=afterok:$AFTER} -N "sv_pepo_${m}_${pepo}_$db" -l nodes=1:ppn=$c -l walltime=72:00:00 \
                        -v "MODELS=$m,TRUNCATION=$pepo,DBETAS=$db,BETAS=$BETAS,ONLY_BETAS=true,CORES=$c" development/hpc/runs/job_pepos.pbs)
                    pepo_job[$key]=${id%%.*}
                fi
                dep=${pepo_job[$key]}
                extra=",CE_PEPO_TRUNCATION=$pepo,CE_PEPO_DBETA=$db"
            fi
            # the budget leaves an hour for the compilation
            submit ${dep:+-W depend=afterok:$dep} -N "sv_${m}_l${l}_$db" -l nodes=1:ppn=$cores -l walltime=$hours:00:00 \
                -v "CE_TASK=scan_vbpeps,CE_MODEL=$m,CE_CASES=vbpeps_bp,CE_DIMS=$set,CE_BETAS=$BETAS,CE_RUN=$RUN,CE_CORES=$cores,CE_BUDGET_S=$(( (hours - 1) * 3000 )),CE_MAX_OBS_FACTOR=4,CE_MAXITER=2000,CE_BOUNDARY_MAXITER=200,CE_OPTIMIZER_TOL=$TOL,CE_GRADIENT_TOL=$(awk -v t="$TOL" 'BEGIN { printf "%g", t / 10 }')$extra" \
                development/hpc/runs/job_vbpeps.pbs > /dev/null
            n=$((n + 1)); most=$((most + hours * cores))
        done
    done
done
echo "$([ "$DRY" = true ] && echo "Would submit" || echo Submitted) $n vbPEPS jobs and $k PEPO jobs of run $RUN, at most $most core hours for the vbPEPS (the cheap levels need much less). Follow with: squeue --me"
