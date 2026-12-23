#!/bin/bash
# Submits the long runs of all models with the same recipe: the PEPO of PEPO_CHOICE (model_pepos.jl), the BP start, and svd (P = 1/2), the lead-weighted octant and vbPEPS (BP is in every CTMRG job),
# and the tests of the new options: the start (bpinit), P = 0 (sander), the P scan, the hybrid and full-cube projectors (fold) and the vbPEPS scan with correlation lengths (xi).
# First run check_pepo_methods.jl (submit_check_pepo_methods.sh) and fill in PEPO_CHOICE. PARTS chooses the groups; the parts that read PEPO files wait for the jobs of the part pepos (afterok).
set -euo pipefail

# ---------------- settings ----------------
PARTS=${PARTS:-"pepos models general fold sander pscan bpinit xi"}
# the models with their D_CE
RUNS=${RUNS:-"tfim_g2_D3 tfim_g3.5_D3 tfim_g4.5_D3 tfim_layer_D3 bh_a_D3 bh_b_D3 heis_af_D4 xxz_d2_D4 xy_h1.5_D3"}
CORES=4
CORES_D5=5                                     # a CTMRG step at D_CE = 5 needs more memory
BUDGET_CORE_S=$(( 64 * 3600 * 12 / 10 ))       # per case: 64 core hours for the 10 β near the transition, and the same per β for the two high β
WALLTIME=30:00:00
PEPO_WALLTIME=24:00:00
CASES=${CASES:-"svd_P05 octantleadweighted vbpeps_bp"}
# dims (chienv_chipeps) per D_CE: about the same cost
dims_ctmrg()  { case $1 in 3) echo 17_5 ;; 4) echo 16_5 ;; 5) echo 14_5 ;; *) echo "no CTMRG dims for D_CE $1" >&2; return 1 ;; esac; }
dims_vbpeps() { case $1 in 3) echo 18_5 ;; 4) echo 18_5 ;; 5) echo 16_5 ;; *) echo "no vbPEPS dims for D_CE $1" >&2; return 1 ;; esac; }
DIMS_GENERAL=10_4                              # the octant without cube symmetry: for the layered model (instead of the octant) and the part general
OCTANT_MAXITER=1000
# general: the octant without cube symmetry on the real PEPO without cube symmetry of bh_a, and the symmetric octant at the same dims
GENERAL_RUN=bh_a_D3
# fold: the hybrid projector (octantfold, the exponent Ξ of the lowest free energy) and the projectors of the full cube (octantfull) at the same dims, model:dims. The cost grows fast, about (χenv χpeps² D_CE)⁴
FOLD_CASES=${FOLD_CASES:-"octantfold octantfull"}
FOLD=${FOLD:-"ising_g0_D2:6_2 ising_g0_D2:5_3 ising_g0_D2:5_4 tfim_g4.5_D3:6_2 tfim_g4.5_D3:5_3"}
# sander: P = 0 from the random start without the stagnation stop, m every TRACE iterations
TEST_RUN=tfim_g4.5_D3
TEST_DIMS=16_5
SANDER_BETAS=0.355_0.37_0.385
# pscan: the exponent P for every model at small dims (one job per model; P = 0 from the random start, because from the BP start its m does not settle), and three P at TEST_DIMS for TEST_RUN to see the effect of χ
PSCAN_RUNS=${PSCAN_RUNS:-"ising_g0_D2 $RUNS"}
PSCAN_DIMS=12_4
PSCAN_CASES="svd_P0long+svd_P010+svd_P015+svd_P020+svd_P030+svd_P05"
PSCAN_BIG_BETAS=0.34_0.36_0.37_0.38_0.39_0.41
PSCAN_BIG_CASES=${PSCAN_BIG_CASES-"svd_P015 svd_P020 svd_P030"}
# bpinit: the random start at the dims of the part models (which has the BP start), four β around the transition
BPINIT_BETAS=0.34_0.37_0.39_0.41
# xi: the near-βc vbPEPS scan again, with the transfer spectra (correlation lengths) and the final states; XI_ROUND=2 submits the larger sets of submit_scan.sh instead
XI_SETS=${XI_SETS:-"9_3_2 12_3_2 15_3_2 11_4_2 14_4_2 16_4_2 8_2_2 10_2_2"}
AFTER=${AFTER:-}                               # job ids (separated by :) that every job waits for
# ------------------------------------------

RUN=${RUN:-$(date +%Y%m%d_%H%M)}
PEPO_JOBS=""
RUN_PREFIX=""
dep() { local ids=${AFTER}${PEPO_JOBS:+${AFTER:+:}$PEPO_JOBS}; [ -n "$ids" ] && echo "-W depend=afterok:$ids" || true; }
dce() { echo "${1##*_D}"; }
n=0
ctmrg() {   # name run chienv_chipeps case budget_core_s extra
    local D; D=$(dce "$2"); local c=$CORES; [ "$D" -ge 5 ] && c=$CORES_D5
    [[ $4 == octant* && $4 != octantfold && $4 != octantfull ]] && set -- "$1" "$2" "$3" "$4" "$5" ",CE_COMPARE_MAXITER=$OCTANT_MAXITER$6"
    qsub $(dep) -N "$1" -l nodes=1:ppn=$c -l walltime=$WALLTIME \
        -v "MODEL=$2,DIMS=$3_$D,CASE=$4,CORES=$c,RUN=${RUN_PREFIX}${RUN}_$2,BUDGET_S=$(( $5 / c ))$6" development/hpc/job_models_compare.pbs
    n=$((n + 1))
}
vbpeps() {  # name run
    local D; D=$(dce "$2")
    qsub $(dep) -N "$1" -l nodes=1:ppn=$CORES -l walltime=$WALLTIME \
        -v "MODEL=$2,DIMS=$(dims_vbpeps "$D")_$D,CASE=vbpeps_bp,CORES=$CORES,RUN=${RUN}_$2,BETAS=octvb,BUDGET_S=$(( BUDGET_CORE_S / CORES )),CE_COMPARE_BOUNDARY_MAXITER=100" development/hpc/job_models_vbpeps.pbs
    n=$((n + 1))
}
for part in $PARTS; do
    case $part in
        pepos)   for r in $RUNS ising_g0_D2; do
                     id=$(qsub ${AFTER:+-W depend=afterok:$AFTER} -N "pepos_$r" -l walltime=$PEPO_WALLTIME -v "MODELS=$r" development/hpc/job_models_pepos.pbs)
                     PEPO_JOBS=${PEPO_JOBS:+$PEPO_JOBS:}${id%%.*}; n=$((n + 1))
                 done ;;
        models)  for r in $RUNS; do
                     d=$(dims_ctmrg "$(dce "$r")")
                     for c in $CASES; do
                         if [ "$c" = vbpeps_bp ]; then vbpeps "v_$r" "$r"
                         elif [[ $c == octant* && $r == tfim_layer* ]]; then ctmrg "m_${r}_general" "$r" $DIMS_GENERAL octantgeneral $BUDGET_CORE_S ",BETAS=octvb"
                         else ctmrg "m_${r}_$c" "$r" "$d" "$c" $BUDGET_CORE_S ",BETAS=octvb"; fi
                     done
                 done ;;
        general) for c in octantgeneral octantleadweighted; do ctmrg "g_${GENERAL_RUN}_$c" $GENERAL_RUN $DIMS_GENERAL $c $(( BUDGET_CORE_S / 2 )) ",BETAS=octvb"; done ;;
        fold)    for rd in $FOLD; do for c in $FOLD_CASES; do ctmrg "${c#octant}_${rd/:/_}" "${rd%%:*}" "${rd#*:}" $c $BUDGET_CORE_S ",CE_COMPARE_MAXITER=$([ $c = octantfull ] && echo 300 || echo 100)"; done; done ;;
        sander)  ctmrg sander_svd_P0long $TEST_RUN $TEST_DIMS svd_P0long $(( 64 * 3600 )) ",BETAS=$SANDER_BETAS,CE_COMPARE_MAXITER=1000,CE_COMPARE_TRACE=100" ;;
        # the run names of pscan and bpinit sort before all others: the plots keep the rows of the part models
        pscan)   RUN_PREFIX=0_pscan_
                 for r in $PSCAN_RUNS; do ctmrg "pscan_$r" "$r" $PSCAN_DIMS "$PSCAN_CASES" $(( 12 * 3600 )) ",BETAS=octvb,CE_COMPARE_MAXITER=400"; done
                 for c in $PSCAN_BIG_CASES; do ctmrg "pscan_${TEST_DIMS}_$c" $TEST_RUN $TEST_DIMS $c $(( 32 * 3600 )) ",BETAS=$PSCAN_BIG_BETAS,CE_COMPARE_MAXITER=400"; done
                 RUN_PREFIX="" ;;
        bpinit)  RUN_PREFIX=0_random_
                 for c in svd_P05 octantleadweighted; do
                     ctmrg "bpinit_$c" $TEST_RUN "$(dims_ctmrg "$(dce $TEST_RUN)")" $c $(( 24 * 3600 )) ",BETAS=$BPINIT_BETAS,CE_COMPARE_INIT=random"
                 done; RUN_PREFIX="" ;;
        xi)      ONLY=vbpepsbpc ONLY_SETS="$XI_SETS" XI=true XI_ROUND="${XI_ROUND:-1}" AFTER="$AFTER" bash development/hpc/submit_scan.sh; n=$((n + 1)) ;;
        *)       echo "unknown part $part (use pepos, models, general, fold, sander, pscan, bpinit, xi)"; exit 1 ;;
    esac
done
echo "Submitted $n jobs (or groups) of run ${RUN}. Follow with: squeue --me"
