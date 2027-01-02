#!/bin/bash
# The scan of the bond dimensions of the algorithms: one job per model, case and (χenv, χpeps) of development/scan_algorithms/scan_sets.csv; the results go to data/scan_algorithms/<model>/results.csv.
# MODELS=tfim_g4.5_D3 CASES="octantleadweighted vbpeps_bp" bash development/hpc/runs/submit_scan.sh: all β of the comparison (KIND=wide)
# MODELS=tfim_g4.5_D3 KIND=near bash development/hpc/runs/submit_scan.sh: vbPEPS around βc with the correlation lengths, for extrapolation.jl
set -euo pipefail

# ---------------- settings ----------------
MODELS=${MODELS:-}                             # with their D_CE: tfim_g0 (exact, D_CE 2) or <model>_D<D_CE>
KIND=${KIND:-wide}                             # wide or near
CASES=${CASES:-$([ "$KIND" = near ] && echo vbpeps_bp || true)}
SETS=${SETS:-}                                 # only these sets, for example "12_3 15_3"; empty: all sets of scan_sets.csv
BETAS=${BETAS:-}                               # other β (separated by _); empty: spread (wide) or near (near)
BUDGET_CORE_H=${BUDGET_CORE_H:-$([ "$KIND" = near ] && echo 600 || echo 64)}   # at most this per job; the small sets need much less, and only the time that is used counts
STALL_TOL=${STALL_TOL:-1e-9}                   # near: the optimization stops when f goes down by less than this; stricter than elsewhere, because f is very flat around βc
TOL=${TOL:-1e-6}                               # near: the gradient norm where the optimization stops (the tolerance of the gradient itself is a tenth of it)
TRUNCATION=${TRUNCATION:-}                     # the truncation method of the PEPO, if it is not that of models.jl
AFTER=${AFTER:-}                               # job ids (separated by :) that these jobs wait for
DRY=${DRY:-}                                   # true: only print the jobs
CORES_CTMRG=4
CORES_VBPEPS=${CORES_VBPEPS:-}                 # empty: what the memory of the set needs (cores.sh)
WALLTIME_CTMRG=20:00:00
WALLTIME_VBPEPS=72:00:00
MAX_H_VBPEPS=66                                # no budget longer than this, so that the job ends before the walltime
# ------------------------------------------

source development/hpc/runs/cores.sh
[ -n "$MODELS" ] && [ -n "$CASES" ] || { echo 'Choose the models and the cases, for example MODELS=tfim_g4.5_D3 CASES="octantleadweighted vbpeps_bp", or KIND=near'; exit 1; }
submit() { if [ "$DRY" = true ]; then echo "qsub $*"; else qsub "$@"; fi; }
RUN=${RUN:-$(date +%Y%m%d_%H%M)}
n=0
for m in $MODELS; do
    D=${m##*_D}; [ "$D" = "$m" ] && { [ "$m" = tfim_g0 ] || { echo "$m: give D_CE too, for example ${m}_D3"; exit 1; }; D=2; }
    base=${m%_D$D}
    [ -n "$AFTER" ] || [ "$DRY" = true ] || ls data/pepos/$base/D${D}_*.jld2 > /dev/null 2>&1 || { echo "No PEPO file of $m in data/pepos/$base: run submit_pepos.sh first"; exit 1; }
    for c in $CASES; do
        sets=${SETS:-$(tr -d '\r' < development/scan_algorithms/scan_sets.csv | awk -F, -v D="$D" -v k="$KIND" -v c="$c" '$1 == D && $2 == k && $3 == c { print $4 }')}
        [ -n "$sets" ] || { echo "No sets for $c, D_CE $D, $KIND in scan_sets.csv: give SETS"; exit 1; }
        for d in $sets; do
            common="CE_TASK=scan_algorithms,CE_MODEL=$m,CE_CASES=$c,CE_DIMS=$d,CE_RUN=$RUN,CE_MAX_OBS_FACTOR=1.2${TRUNCATION:+,CE_PEPO_TRUNCATION=$TRUNCATION}"
            if [ "$c" = vbpeps_bp ]; then
                cores=${CORES_VBPEPS:-$(vbpeps_cores "$d" "$D")}
                budget_s=$(( BUDGET_CORE_H * 3600 / cores )); [ $budget_s -le $(( MAX_H_VBPEPS * 3600 )) ] || budget_s=$(( MAX_H_VBPEPS * 3600 ))
                extra="CE_BETAS=${BETAS:-spread}"
                [ "$KIND" = near ] && extra="CE_BETAS=${BETAS:-near},CE_XI=true,CE_STALL_TOL=$STALL_TOL,CE_BOUNDARY_TOL=1e-7,CE_MAXITER=2000,CE_BOUNDARY_MAXITER=200,CE_OPTIMIZER_TOL=$TOL,CE_GRADIENT_TOL=$(awk -v t="$TOL" 'BEGIN { printf "%g", t / 10 }')"
                submit ${AFTER:+-W depend=afterok:$AFTER} -N "scan_${m}_$d" -l nodes=1:ppn=$cores -l walltime=$WALLTIME_VBPEPS \
                    -v "$common,$extra,CE_CORES=$cores,CE_BUDGET_S=$budget_s" development/hpc/runs/job_vbpeps.pbs
            else
                submit ${AFTER:+-W depend=afterok:$AFTER} -N "scan_${m}_${c}_$d" -l nodes=1:ppn=$CORES_CTMRG -l walltime=$WALLTIME_CTMRG \
                    -v "$common,CE_BETAS=${BETAS:-spread},CE_CORES=$CORES_CTMRG,CE_BUDGET_S=$(( BUDGET_CORE_H * 3600 / CORES_CTMRG ))" development/hpc/runs/job_ctmrg.pbs
            fi
            n=$((n + 1))
        done
    done
done
echo "$([ "$DRY" = true ] && echo "Would submit" || echo Submitted) $n jobs of run $RUN, at most $(( n * BUDGET_CORE_H )) core hours. Follow with: squeue --me"
