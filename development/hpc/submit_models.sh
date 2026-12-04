#!/bin/bash
# Submits the BP comparison (models_3D_CE_bp_compare.jl) and its vbPEPS part (models_3D_CE_vbpeps_compare.jl): one job per model and case, cold start
# at every β, 64 core hours each. Needs the model PEPO files (job_models_pepos.pbs).
# bh_a only gets the :svd cases and no vbPEPS (its O is not cube symmetric, see model_pepos.jl).
set -euo pipefail

# ---------------- settings ----------------
# Equal budgets: every method gets the dims that use about its 64 core hours for the 10 β of a model. PARTS chooses which groups we submit;
# PARTS, SVD_CASES, VBPEPS_CASE, RUN and the bh_a settings can also be given on the command line (PARTS="svd vbpeps" bash submit_models.sh).
PARTS=${PARTS:-"svd octant vbpeps bh_a"}       # svd, octant (all three variants), lead (octantleadweighted only), vbpeps, bh_a, high
CORES=4                                        # an octant case that runs out of memory goes again on 5 cores
WALLTIME=18:00:00                              # 64 core hours on 4 cores = 16 h, plus compilation
MAXITER=300
MODELS="tfim_g2 tfim_g3.5 tfim_g4.5 bh_b"
# svd_P0 never converged (no progress in ϵ); of the P = 0 cases we only keep svdclass_P0 (P = 0 with class projectors)
SVD_CASES=${SVD_CASES:-"svd_P05+svdclass_P0"}
SVD_DIMS=16_6_3                                # χenv/χpeps between 2 and 3; about 2 × the cost of (16,5,3) per β
OCTANT_CASES="octantunweighted+octantsigmaweighted"
OCTANT_DIMS=16_5_3                             # these two variants already used 70–95 % of the budget at (16,5,3)
OCTANT_LEAD_DIMS=17_5_3                        # octantleadweighted converges in about half the time of the other two: a larger χenv ((16,6,3) needs about 7 GiB and more than its budget)
# bh_a: D_CE = 4 makes a CTMRG step expensive; (15,5,4) used about 25 of its 64 core hours and 5.2 GiB, (16,6,4) was far too slow.
# (16,5,4) has χenv/χpeps 3.2, just above our rule; if 4 cores (7.4 GiB) are not enough memory, 5 cores. All three can be given on the command line.
BH_A=${BH_A:-"bh_a:16_5_4:svd_P05+svdclass_P0"}
BH_A_CORES=${BH_A_CORES:-4}
BH_A_WALLTIME=${BH_A_WALLTIME:-18:00:00}
# vbPEPS (BetterPEPSKit, fixed environment, the BP start or the start rule of compare_tools.jl); walltime 1.5 × the budget (every β gets at least half its fair share)
VBPEPS_DIMS=18_5_3                             # χenv ≥ 0.64 χpeps²; about 0.73 × the cost per call of (20,5,3)
# octant, lead and vbpeps run the β "octvb" of model_pepos.jl (betas_octvb or betas, and the two betas_high): 12 β with the budget per β of
# the main runs (64 core hours / 10 β); the octant cases stop at ϵ < 1e-6 or OCTANT_MAXITER iterations
OCTVB_EXTRA=",BETAS=octvb,BUDGET_S=$(( 12 * 64 * 3600 / 10 / CORES ))"
OCTANT_MAXITER=1000
OCTVB_WALLTIME=24:00:00
WALLTIME_VBPEPS=30:00:00
VBPEPS_CASE=${VBPEPS_CASE:-vbpeps_bp}             # vbpeps_bp: the BP start with the guard; vbpeps_cold: the start rule; vbpeps_guard: the start rule with the guard
# vbpeps: the β "octvb" with the budget per β of the main runs (bh_b has 13 β)
VBPEPS_BOUNDARY_MAXITER=100                   # as the runs of 2 Dec (300 gave no gain near βc and was 2.8 × slower)
VBPEPS_EXTRA=",BETAS=octvb,BUDGET_PER_BETA_S=$(( 64 * 3600 / 10 / CORES )),CE_COMPARE_BOUNDARY_MAXITER=$VBPEPS_BOUNDARY_MAXITER"
# high: the betas_high of every model (model_pepos.jl) for all cases at the dims of their main runs, with the same budget per β (64 core hours / 10 β)
SVDCLASS_DIMS=16_5_3                           # svdclass_P0 of these models ran at (16,5,3)
HIGH_WALLTIME=06:00:00
AFTER=${AFTER:-}                               # job ids (separated by :) these jobs wait for, e.g. the PEPO job
# ------------------------------------------

RUN=${RUN:-$(date +%Y%m%d_%H%M)}
DEP=${AFTER:+-W depend=afterok:$AFTER}
EXTRA=""; SUFFIX=""; ITER=""                  # set by some parts: extra job variables, a name suffix and an iteration cap
submit_ctmrg() {   # model dims cases [cores walltime]
    local cores=${4:-$CORES} walltime=${5:-$WALLTIME}
    for c in ${3//+/ }; do
        qsub $DEP -N "m_${1}_$c$SUFFIX" -l nodes=1:ppn=$cores -l walltime=$walltime \
            -v "MODEL=$1,DIMS=$2,CASE=$c,CORES=$cores,RUN=${RUN}_$1,CE_COMPARE_MAXITER=${ITER:-$MAXITER}$EXTRA" development/hpc/job_models_compare.pbs
    done
}
high_extra() { EXTRA=",BETAS=high,BUDGET_S=$(( 2 * 64 * 3600 / 10 / $1 ))"; SUFFIX="_high"; }   # 2 β with the budget per β of the main runs
for part in $PARTS; do
    case $part in
        svd)    for m in $MODELS; do submit_ctmrg "$m" "$SVD_DIMS" "$SVD_CASES"; done ;;
        octant) EXTRA=$OCTVB_EXTRA; ITER=$OCTANT_MAXITER
                for m in $MODELS; do
                    submit_ctmrg "$m" "$OCTANT_DIMS" "$OCTANT_CASES" "$CORES" "$OCTVB_WALLTIME"
                    submit_ctmrg "$m" "$OCTANT_LEAD_DIMS" octantleadweighted "$CORES" "$OCTVB_WALLTIME"
                done
                EXTRA=""; ITER="" ;;
        lead)   EXTRA=$OCTVB_EXTRA; ITER=$OCTANT_MAXITER
                for m in $MODELS; do submit_ctmrg "$m" "$OCTANT_LEAD_DIMS" octantleadweighted "$CORES" "$OCTVB_WALLTIME"; done
                EXTRA=""; ITER="" ;;
        bh_a)   IFS=: read -r m dims cases <<< "$BH_A"; submit_ctmrg "$m" "$dims" "$cases" "$BH_A_CORES" "$BH_A_WALLTIME" ;;
        vbpeps) for m in $MODELS; do
                    qsub $DEP -N "v_${m}_${VBPEPS_CASE#vbpeps_}" -l nodes=1:ppn=$CORES -l walltime=$WALLTIME_VBPEPS \
                        -v "MODEL=$m,DIMS=$VBPEPS_DIMS,CASE=$VBPEPS_CASE,CORES=$CORES,RUN=${RUN}_$m$VBPEPS_EXTRA" development/hpc/job_models_vbpeps.pbs
                done ;;
        high)   high_extra $CORES
                for m in $MODELS; do
                    submit_ctmrg "$m" "$SVD_DIMS" svd_P05 "$CORES" "$HIGH_WALLTIME"
                    submit_ctmrg "$m" "$SVDCLASS_DIMS" svdclass_P0 "$CORES" "$HIGH_WALLTIME"
                    submit_ctmrg "$m" "$OCTANT_DIMS" "$OCTANT_CASES" "$CORES" "$HIGH_WALLTIME"
                    submit_ctmrg "$m" "$OCTANT_LEAD_DIMS" octantleadweighted "$CORES" "$HIGH_WALLTIME"
                    qsub $DEP -N "v_${m}_high" -l nodes=1:ppn=$CORES -l walltime=$HIGH_WALLTIME \
                        -v "MODEL=$m,DIMS=$VBPEPS_DIMS,CASE=$VBPEPS_CASE,CORES=$CORES,RUN=${RUN}_$m$EXTRA" development/hpc/job_models_vbpeps.pbs
                done
                IFS=: read -r m dims cases <<< "$BH_A"; high_extra $BH_A_CORES; submit_ctmrg "$m" "$dims" "$cases" "$BH_A_CORES" "$HIGH_WALLTIME"
                EXTRA=""; SUFFIX="" ;;
        *)      echo "unknown part $part (use svd, octant, lead, vbpeps, bh_a, high)"; exit 1 ;;
    esac
done
echo "Submitted $PARTS of run ${RUN}_*. Follow with: squeue -u \$USER ; grep -h OBS m_*.o* v_*.o*"
