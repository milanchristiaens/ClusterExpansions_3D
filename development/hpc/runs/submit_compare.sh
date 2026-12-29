#!/bin/bash
# The comparison of the algorithms: one job per model and case, every algorithm at one (χenv, χpeps), cold start at every β, the same budget for every case.
# MODELS="tfim_g4.5_D3 heis_af_D4" bash development/hpc/runs/submit_compare.sh; the results go to data/comparing_algorithms/<model>/results.csv. The PEPO files must be there (submit_pepos.sh).
set -euo pipefail

# ---------------- settings ----------------
MODELS=${MODELS:-}                             # with their D_CE: tfim_g0 (exact, D_CE 2) or <model>_D<D_CE>
CASES=${CASES:-"svd_P05 octantleadweighted vbpeps_bp"}   # vbpeps_bp or the cases of run_ctmrg.jl; the layered model gets octantgeneral instead of the other octants
DIMS=${DIMS:-}                                 # chienv_chipeps for all cases; empty: the table below
BETAS=${BETAS:-compare}                        # compare (betas and betas_high of models.jl), near, high or a list separated by _
BUDGET_CORE_H=${BUDGET_CORE_H:-77}             # core hours per case: 64 for the ten β near the transition, and the same per β for the two high β
CORES=${CORES:-4}                              # of the CTMRG3D cases
CORES_VBPEPS=${CORES_VBPEPS:-3}
WALLTIME=${WALLTIME:-30:00:00}
TRUNCATION=${TRUNCATION:-}                     # the truncation method of the PEPO, if it is not bp_beta
DBETAS=${DBETAS:-}                             # the vbPEPS also runs on the PEPOs with these other Δβ, for the extrapolation to Δβ = 0, for example "0.0025 0.01"
EXTRA=${EXTRA:-}                               # more settings of the run scripts, for example "CE_INIT=random,CE_TRACE=100"
AFTER=${AFTER:-}                               # job ids (separated by :) that these jobs wait for
RUN=${RUN:-$(date +%Y%m%d_%H%M)}
# about 64 core hours for ten β, per D_CE
dims() {   # case D_CE
    case $1:$2 in
        svd_*:2) echo 18_6 ;; oblique*:2|octantleadweighted:2) echo 17_6 ;; octantgeneral:*) echo 10_4 ;; octantfold:*|octantfull*:*) echo 6_2 ;; octant*:2) echo 16_6 ;; vbpeps_bp:2) echo 24_5 ;;
        vbpeps_bp:3|vbpeps_bp:4) echo 18_5 ;; vbpeps_bp:5) echo 16_5 ;;
        *:3) echo 17_5 ;; *:4) echo 16_5 ;; *:5) echo 14_5 ;; *) echo "no dims for $1 at D_CE $2: give DIMS" >&2; return 1 ;;
    esac
}
# ------------------------------------------

[ -n "$MODELS" ] || { echo 'Choose the models, for example MODELS="tfim_g0 tfim_g4.5_D3"'; exit 1; }
n=0
for m in $MODELS; do
    D=${m##*_D}; [ "$D" = "$m" ] && { [ "$m" = tfim_g0 ] || { echo "$m: give D_CE too, for example ${m}_D3"; exit 1; }; D=2; }
    base=${m%_D$D}
    [ -n "$AFTER" ] || ls data/pepos/$base/D${D}_*.jld2 > /dev/null 2>&1 || { echo "No PEPO file of $m in data/pepos/$base: run submit_pepos.sh first"; exit 1; }
    for c in $CASES; do
        [[ $base == tfim_layer && $c == octant* ]] && c=octantgeneral
        d=${DIMS:-$(dims "$c" "$D")}
        cores=$CORES; [[ $D -ge 5 && $c != vbpeps_bp ]] && cores=$(( CORES > 5 ? CORES : 5 ))   # a CTMRG step at D_CE = 5 needs more memory
        job=ctmrg; [ "$c" = vbpeps_bp ] && { job=vbpeps; cores=$CORES_VBPEPS; }
        dbs=model; [[ $c == vbpeps_bp && $m != tfim_g0 ]] && dbs="model $DBETAS"
        for db in $dbs; do
            name=${m}_$c; dbeta=""
            [ "$db" = model ] || { name=${name}_$db; dbeta=",CE_PEPO_DBETA=$db"; }
            qsub ${AFTER:+-W depend=afterok:$AFTER} -N "$name" -l nodes=1:ppn=$cores -l walltime=$WALLTIME \
                -v "CE_TASK=comparing_algorithms,CE_MODEL=$m,CE_CASES=$c,CE_DIMS=$d,CE_BETAS=$BETAS,CE_RUN=$RUN,CE_CORES=$cores,CE_BUDGET_S=$(( BUDGET_CORE_H * 3600 / cores ))${TRUNCATION:+,CE_PEPO_TRUNCATION=$TRUNCATION}$dbeta${EXTRA:+,$EXTRA}" \
                development/hpc/runs/job_$job.pbs
            n=$((n + 1))
        done
    done
done
echo "Submitted $n jobs of run $RUN, at most $(( n * BUDGET_CORE_H )) core hours and the compilation. Follow with: squeue --me"
