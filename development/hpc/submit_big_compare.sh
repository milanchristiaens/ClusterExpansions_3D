#!/bin/bash
# Submits the big compare jobs at once (CTMRG3D :svd and :oblique, the three CTMRG3DOctant variants and vbPEPS), each with its own dimensions, on the exact PEPO.
# All cases start cold at every β; vbPEPS has its own 10 β.
# A job gets its dims, β, iteration cap and time budget as environment variables of the compare scripts.
set -euo pipefail

# ---------------- settings ----------------
BETAS="0.195_0.20_0.205_0.21_0.215_0.22_0.225_0.23_0.24_0.25"   # the β of every observation (increasing)
VBPEPS_BETAS="0.195_0.215_0.2175_0.22_0.2225_0.225_0.2275_0.23_0.24_0.25"   # vbPEPS: its own 10 β, more of them close to βc
CORES_CTMRG=4                                  # cores of the CTMRG3D jobs
CORES_VBPEPS=3                                 # cores of the vbPEPS job
BUDGET_CTMRG_S=57600                           # time budget per case: 64 core hours on 4 cores for the 10 β
BUDGET_VBPEPS_S=76800                          # 64 core hours on 3 cores for the 10 β
WALLTIME_CTMRG=20:00:00                        # budget + compilation + the overshoot of one iteration (only the time really used is charged)
WALLTIME_VBPEPS=40:00:00                       # an observation may go over its share (MIN_OBS_FACTOR), so the case up to about 1.5 × the budget
OCT_EIGENSOLVER=block_lanczos                  # eigensolver of ρ_F of the octant jobs: block_lanczos, subspace, dense_block_lanczos or dense_eigen
# job name:case:dims (chienv_chipeps_DCE; D_CE = 2 for the exact PEPO):cap (CTMRG3D: iterations, vbPEPS: LBFGS iterations);
# octantleadweighted converges in about half the time of the other octant variants, so it gets a larger χenv; octant: stop at ϵ < 1e-6 or 1000 iterations
CTMRG_JOBS="svd:svd_cold_auto:18_6_2:200 oblique:oblique_cold_auto:17_6_2:275 octantunweighted:octantunweighted_cold:16_6_2:1000 octantsigmaweighted:octantsigmaweighted_cold:16_6_2:1000 octantleadweighted:octantleadweighted_cold:17_6_2:1000"
# vbPEPS from the BP start state with the guard, the default vbPEPS method; its run name ends in _big_vbpepsbp
VBPEPS_BP_JOB=${VBPEPS_BP_JOB:-"vbpepsbp:false_cold_bp:24_5_2:1000"}
VBPEPS_JOB="vbpeps:false_cold:24_5_2:1000"     # vbPEPS (BetterPEPSKit, fixed environment, start rule); the time limit stops it before 1000 if needed
# the same vbPEPS with the guard of FastBpeps.bpeps_optimize (a fresh check every GUARD_EVERY iterations); its run name ends in _big_vbpepsguard
VBPEPS_GUARD_JOB=${VBPEPS_GUARD_JOB:-"vbpepsguard:false_cold:24_5_2:1000"}
# the top set of the near-βc scan (method vbpepsbpc of submit_scan.sh): its own β, tolerances and boundary iterations; run name ends in _big_vbpepsbpc
VBPEPS_BPC_JOB=${VBPEPS_BPC_JOB:-"vbpepsbpc:false_cold_bp:28_6_2:2000"}
BPC_BETAS="0.22_0.2205_0.2208_0.221_0.2212_0.2214_0.2215_0.2216_0.2217_0.2218_0.222_0.2225_0.225_0.23"
BPC_SETTINGS=",CE_COMPARE_OPTIMIZER_TOL=1e-6,CE_COMPARE_GRADIENT_TOL=1e-7"
BPC_BOUNDARY_MAXITER=200
GUARD_EVERY=50
VBPEPS_BOUNDARY_MAXITER=100                     # boundary CTMRG iterations per cost-function call of vbPEPS (as the run of 2 Dec)
PARTS=${PARTS:-"ctmrg vbpepsbp"}               # which jobs: ctmrg, vbpepsbp, vbpepsbpc, vbpeps, vbpepsguard (on the command line: PARTS=vbpepsbp bash submit_big_compare.sh)
CTMRG_ONLY=${CTMRG_ONLY:-}                     # only these CTMRG jobs (names separated by spaces, e.g. "svd oblique"); empty: all of CTMRG_JOBS
# ------------------------------------------

squeue -u "$USER" -h -o %j | grep -qx pepos && { echo "The pepos job is still queued or running: wait until it has finished (the PEPO files need the new β)."; exit 1; }
RUN=$(date +%Y%m%d_%H%M)
common="CE_COMPARE_PEPO=exact"
submit_vbpeps() {   # job [extra variables] [β] [boundary maxiter]
    IFS=: read -r name case dims cap <<< "$1"
    qsub -N "big_$name" -l nodes=1:ppn=$CORES_VBPEPS -l walltime=$WALLTIME_VBPEPS \
        -v "PROFILE=pilot,IMPL=betterpepskit,CORES=$CORES_VBPEPS,CASE=$case,DIMS=$dims,RUN=${RUN}_big_$name,$common,CE_COMPARE_BETAS=${3:-$VBPEPS_BETAS},CE_COMPARE_MAXITER=$cap,CE_COMPARE_BUDGET_S=$BUDGET_VBPEPS_S,CE_COMPARE_BOUNDARY_MAXITER=${4:-$VBPEPS_BOUNDARY_MAXITER}${2:-}" \
        development/hpc/job_vbpeps_compare.pbs
}
[[ " $PARTS " == *" ctmrg "* ]] && for job in $CTMRG_JOBS; do
    IFS=: read -r name case dims cap <<< "$job"
    [[ -n "$CTMRG_ONLY" && " $CTMRG_ONLY " != *" $name "* ]] && continue
    profile=pilot; [[ $name == octant* ]] && profile=pilot_octant
    qsub -N "big_$name" -l nodes=1:ppn=$CORES_CTMRG -l walltime=$WALLTIME_CTMRG \
        -v "PROFILE=$profile,CORES=$CORES_CTMRG,CASE=$case,DIMS=$dims,RUN=${RUN}_big_$name,$common,CE_COMPARE_BETAS=$BETAS,CE_COMPARE_MAXITER=$cap,CE_COMPARE_BUDGET_S=$BUDGET_CTMRG_S,CE_COMPARE_VERBOSITY=1,CE_COMPARE_OCTANT_EIGENSOLVER=$OCT_EIGENSOLVER" \
        development/hpc/job_ctmrg_compare.pbs
done
[[ " $PARTS " == *" vbpepsbp "* ]] && submit_vbpeps "$VBPEPS_BP_JOB" ",CE_COMPARE_GUARD_EVERY=$GUARD_EVERY"
[[ " $PARTS " == *" vbpepsbpc "* ]] && submit_vbpeps "$VBPEPS_BPC_JOB" ",CE_COMPARE_GUARD_EVERY=$GUARD_EVERY$BPC_SETTINGS" "$BPC_BETAS" "$BPC_BOUNDARY_MAXITER"
[[ " $PARTS " == *" vbpeps "* ]] && submit_vbpeps "$VBPEPS_JOB"
[[ " $PARTS " == *" vbpepsguard "* ]] && submit_vbpeps "$VBPEPS_GUARD_JOB" ",CE_COMPARE_GUARD_EVERY=$GUARD_EVERY"
echo "Submitted run ${RUN}_big_*. Follow with: squeue -u \$USER ; grep -h OBS big_*.o*"
