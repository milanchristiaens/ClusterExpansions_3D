#!/bin/bash
# Submits the BP comparison (models_3D_CE_bp_compare.jl) and its vbPEPS part (models_3D_CE_vbpeps_compare.jl): one job per model and case, cold start
# at every β, 64 core hours each. Needs the model PEPO files (job_models_pepos.pbs).
# bh_a only gets the :svd cases and no vbPEPS (its O is not cube symmetric, see model_pepos.jl).
set -euo pipefail

# ---------------- settings ----------------
# Equal budgets: every method gets the dims that use about its 64 core hours for the 10 β of a model. PARTS chooses which groups we submit;
# PARTS, SVD_CASES, RUN and the bh_a settings can also be given on the command line (PARTS="svd vbpeps" bash submit_models.sh).
PARTS=${PARTS:-"svd octant vbpeps bh_a"}       # svd, octant (all three variants), lead (octantleadweighted only), vbpeps, bh_a
CORES=4                                        # an octant case that runs out of memory goes again on 5 cores
WALLTIME=18:00:00                              # 64 core hours on 4 cores = 16 h, plus compilation
MAXITER=300
MODELS="tfim_g2 tfim_g3.5 tfim_g4.5 bh_b"
# svd_P0 never converged (no progress in ϵ); of the P = 0 cases we only keep svdclass_P0 (P = 0 with class projectors)
SVD_CASES=${SVD_CASES:-"svd_P05+svdclass_P0"}
SVD_DIMS=16_6_3                                # χenv/χpeps between 2 and 3; about 2 × the cost of (16,5,3) per β
OCTANT_CASES="octantunweighted+octantsigmaweighted"
OCTANT_DIMS=16_5_3                             # these two variants already used 70–95 % of the budget at (16,5,3)
OCTANT_LEAD_DIMS=16_6_3                        # octantleadweighted converges in about half the time of the other two: a larger χpeps (the dims of svd)
# bh_a: D_CE = 4 makes a CTMRG step expensive; (15,5,4) used about 25 of its 64 core hours and 5.2 GiB, (16,6,4) was far too slow.
# (16,5,4) has χenv/χpeps 3.2, just above our rule; if 4 cores (7.4 GiB) are not enough memory, 5 cores. All three can be given on the command line.
BH_A=${BH_A:-"bh_a:16_5_4:svd_P05+svdclass_P0"}
BH_A_CORES=${BH_A_CORES:-4}
BH_A_WALLTIME=${BH_A_WALLTIME:-18:00:00}
# vbPEPS (BetterPEPSKit, fixed environment, start rule of compare_tools.jl): the same 10 β as the other cases, so also 64 core hours;
# walltime 1.5 × the budget of 16 h (every β gets at least half its fair share) plus compilation
VBPEPS_DIMS=20_5_3                             # χenv ≥ 0.64 χpeps²; about 2 × the cost of (16,5,3) per call
WALLTIME_VBPEPS=26:00:00
# ------------------------------------------

RUN=${RUN:-$(date +%Y%m%d_%H%M)}
submit_ctmrg() {   # model dims cases [cores walltime]
    local cores=${4:-$CORES} walltime=${5:-$WALLTIME}
    for c in ${3//+/ }; do
        qsub -N "m_${1}_$c" -l nodes=1:ppn=$cores -l walltime=$walltime \
            -v "MODEL=$1,DIMS=$2,CASE=$c,CORES=$cores,RUN=${RUN}_$1,CE_COMPARE_MAXITER=$MAXITER" development/hpc/job_models_compare.pbs
    done
}
for part in $PARTS; do
    case $part in
        svd)    for m in $MODELS; do submit_ctmrg "$m" "$SVD_DIMS" "$SVD_CASES"; done ;;
        octant) for m in $MODELS; do submit_ctmrg "$m" "$OCTANT_DIMS" "$OCTANT_CASES"; submit_ctmrg "$m" "$OCTANT_LEAD_DIMS" octantleadweighted; done ;;
        lead)   for m in $MODELS; do submit_ctmrg "$m" "$OCTANT_LEAD_DIMS" octantleadweighted; done ;;
        bh_a)   IFS=: read -r m dims cases <<< "$BH_A"; submit_ctmrg "$m" "$dims" "$cases" "$BH_A_CORES" "$BH_A_WALLTIME" ;;
        vbpeps) for m in $MODELS; do
                    qsub -N "v_$m" -l nodes=1:ppn=$CORES -l walltime=$WALLTIME_VBPEPS \
                        -v "MODEL=$m,DIMS=$VBPEPS_DIMS,CASE=vbpeps_cold,CORES=$CORES,RUN=${RUN}_$m" development/hpc/job_models_vbpeps.pbs
                done ;;
        *)      echo "unknown part $part (use svd, octant, lead, vbpeps, bh_a)"; exit 1 ;;
    esac
done
echo "Submitted $PARTS of run ${RUN}_*. Follow with: squeue -u \$USER ; grep -h OBS m_*.o* v_*.o*"
