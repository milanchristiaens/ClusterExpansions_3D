#!/bin/bash
# Submits the bond-dimension scan: every method of the big compare (submit_big_compare.sh) at seven smaller sets of (χenv, χpeps), with the same β,
# cold start at every β, iteration caps, cores and budget as its top set (exact PEPO, D_CE = 2). Run names end in _scan_<method>_<dims>.
# The sets follow the cost table of the guide (estimated cost of the top set: about 1/2, 1/4, ..., down to 1/100 or less).
set -euo pipefail

# ---------------- settings ----------------
BETAS="0.195_0.20_0.205_0.21_0.215_0.22_0.225_0.23_0.24_0.25"
VBPEPS_BETAS="0.195_0.215_0.2175_0.22_0.2225_0.225_0.2275_0.23_0.24_0.25"
CORES_CTMRG=4
CORES_VBPEPS=3
BUDGET_CTMRG_S=57600                           # the budgets of the top sets: the scan jobs need much less, they are only charged for what they use
BUDGET_VBPEPS_S=76800
WALLTIME_CTMRG=20:00:00
WALLTIME_VBPEPS=40:00:00
OCT_EIGENSOLVER=block_lanczos
VBPEPS_BOUNDARY_MAXITER=100                   # as the top set of the big compare
# method:case:cap:sets (sets chienv_chipeps_DCE separated by +); CTMRG3D: 2 <= χenv/χpeps <= 3; vbPEPS: χenv >= 0.64 χpeps²
SVD="svd:svd_cold_auto:200:16_6_2+14_6_2+15_5_2+14_5_2+12_5_2+12_4_2+8_3_2"
OBLIQUE="oblique:oblique_cold_auto:275:14_6_2+14_5_2+12_5_2+12_4_2+10_4_2+9_3_2+6_2_2"
OCTANT_SETS="14_6_2+14_5_2+12_5_2+12_4_2+10_4_2+8_3_2+6_2_2"
OCTANT_LEAD_SETS="15_6_2+15_5_2+13_5_2+12_4_2+11_4_2+9_3_2+6_2_2"   # the same fractions of the larger top set (17,6,2) of octantleadweighted
OCTANTS="octantunweighted:octantunweighted_cold:1000:$OCTANT_SETS octantsigmaweighted:octantsigmaweighted_cold:1000:$OCTANT_SETS octantleadweighted:octantleadweighted_cold:1000:$OCTANT_LEAD_SETS"
# vbPEPS from the BP start state with the guard, the default vbPEPS method (top set: the run ending in _big_vbpepsbp of submit_big_compare.sh)
VBPEPS_BP="vbpepsbp:false_cold_bp:1000:19_5_2+20_4_2+15_4_2+13_4_2+11_4_2+12_3_2+6_3_2"
# vbPEPS with the start rule and the guard of FastBpeps.bpeps_optimize (top set: the run ending in _big_vbpepsguard of submit_big_compare.sh)
VBPEPS="vbpepsguard:false_cold:1000:19_5_2+20_4_2+15_4_2+13_4_2+11_4_2+12_3_2+6_3_2"   # about 1/2, 1/4, ... of the cost per call of the top set (24,5,2) (∝ χenv³χpeps⁴), χenv ≥ 0.64 χpeps²
GUARD_EVERY=50
# the old vbPEPS method: one start after 20 power steps, no guard, no fresh check, no retry (top set: the old runs at (32,7,2) of the big compare)
VBPEPS_K20="vbpepsk20:false_cold_k20:1000:24_6_2+28_5_2+24_5_2+20_5_2+17_5_2+20_4_2+17_4_2+12_3_2"   # top (24,6,2); (32,6,2) and (32,7,2) did not converge
# the near-βc scan of vbPEPS with the BP start: its own β (0.22 to 0.23, densest around βc), stricter tolerances and more boundary iterations
# (top set: the run ending in _big_vbpepsbpc of submit_big_compare.sh); χenv ≈ 4 χpeps, (15,3,2) and (10,2,2) check that a larger χenv adds little; (16,4,2) is the largest set that converges at all β within the budget
VBPEPS_BPC="vbpepsbpc:false_cold_bp:2000:16_4_2+14_4_2+11_4_2+15_3_2+12_3_2+9_3_2+10_2_2+8_2_2"
BPC_BETAS="0.22_0.2205_0.2208_0.221_0.2212_0.2214_0.2215_0.2216_0.2217_0.2218_0.222_0.2225_0.225_0.23"
BPC_SETTINGS=",CE_COMPARE_OPTIMIZER_TOL=1e-6,CE_COMPARE_GRADIENT_TOL=1e-7"
BPC_BOUNDARY_MAXITER=200
BPC_EXTRA_SETS="20_5_2+18_4_2"                  # too expensive for one job of all β: only submitted when named in ONLY_SETS
METHODS="$SVD $OBLIQUE $OCTANTS $VBPEPS_BP $VBPEPS $VBPEPS_K20"   # leave out a method to skip it; vbpepsbpc only with ONLY=vbpepsbpc
ONLY=${ONLY:-}                                 # only these methods (names separated by spaces, e.g. "vbpepsbp"); empty: all of METHODS
ONLY_SETS=${ONLY_SETS:-}                       # only these sets (e.g. "24_6_2"), for a pilot; empty: all sets of the method
ONLY_BETAS=${ONLY_BETAS:-}                     # only these β (e.g. "0.2217_0.2218"), for a pilot; the run name then gets _pilot
ADD_BETAS=${ADD_BETAS:-}                       # vbPEPS only: only these β, added to an existing scan (the run name keeps _scan, so the plot joins them to the set)
BPC_TOL=${BPC_TOL:-}                           # vbpepsbpc only: this optimizer tolerance (e.g. "1e-5", gradient tolerance a tenth of it) instead of those of BPC_SETTINGS
# ------------------------------------------

squeue -u "$USER" -h -o %j | grep -qx pepos && { echo "The pepos job is still queued or running: wait until it has finished (the PEPO files need the new start states)."; exit 1; }
[[ -n "$ONLY_BETAS" && -n "$ADD_BETAS" ]] && { echo "Set ONLY_BETAS or ADD_BETAS, not both."; exit 1; }
RUN=$(date +%Y%m%d_%H%M)
[[ " $ONLY " == *" vbpepsbpc "* ]] && METHODS="$METHODS $VBPEPS_BPC"
n=0
for m in $METHODS; do
    IFS=: read -r name case cap sets <<< "$m"
    [[ -n "$ONLY" && " $ONLY " != *" $name "* ]] && continue
    guard=""; [[ $name == vbpepsguard || $name == vbpepsbp || $name == vbpepsbpc ]] && guard=",CE_COMPARE_GUARD_EVERY=$GUARD_EVERY"
    vbetas=$VBPEPS_BETAS; vmaxiter=$VBPEPS_BOUNDARY_MAXITER; extra=""
    [[ $name == vbpepsbpc ]] && { vbetas=$BPC_BETAS; vmaxiter=$BPC_BOUNDARY_MAXITER; extra=$BPC_SETTINGS; }
    [[ $name == vbpepsbpc && -n "$BPC_TOL" ]] && extra=",CE_COMPARE_OPTIMIZER_TOL=$BPC_TOL,CE_COMPARE_GRADIENT_TOL=$(awk -v t="$BPC_TOL" 'BEGIN { printf "%g", t / 10 }')"
    [[ $name == vbpepsbpc && -n "$ONLY_SETS" ]] && sets="$sets+$BPC_EXTRA_SETS"
    [[ -n "$ONLY_BETAS" ]] && vbetas=$ONLY_BETAS
    [[ -n "$ADD_BETAS" ]] && vbetas=$ADD_BETAS
    for dims in ${sets//+/ }; do
        [[ -n "$ONLY_SETS" && " $ONLY_SETS " != *" $dims "* ]] && continue
        run="${RUN}_scan_${name}_${dims}"; [[ -n "$ONLY_BETAS" ]] && run="${RUN}_pilot_${name}_${dims}"
        if [[ $name == vbpeps* ]]; then
            qsub -N "scan_${name}_$dims" -l nodes=1:ppn=$CORES_VBPEPS -l walltime=$WALLTIME_VBPEPS \
                -v "PROFILE=pilot,IMPL=betterpepskit,CORES=$CORES_VBPEPS,CASE=$case,DIMS=$dims,RUN=$run,CE_COMPARE_PEPO=exact,CE_COMPARE_BETAS=$vbetas,CE_COMPARE_MAXITER=$cap,CE_COMPARE_BUDGET_S=$BUDGET_VBPEPS_S,CE_COMPARE_BOUNDARY_MAXITER=$vmaxiter$guard$extra" \
                development/hpc/job_vbpeps_compare.pbs
        else
            profile=pilot; [[ $name == octant* ]] && profile=pilot_octant
            qsub -N "scan_${name}_$dims" -l nodes=1:ppn=$CORES_CTMRG -l walltime=$WALLTIME_CTMRG \
                -v "PROFILE=$profile,CORES=$CORES_CTMRG,CASE=$case,DIMS=$dims,RUN=$run,CE_COMPARE_PEPO=exact,CE_COMPARE_BETAS=$BETAS,CE_COMPARE_MAXITER=$cap,CE_COMPARE_BUDGET_S=$BUDGET_CTMRG_S,CE_COMPARE_VERBOSITY=1,CE_COMPARE_OCTANT_EIGENSOLVER=$OCT_EIGENSOLVER" \
                development/hpc/job_ctmrg_compare.pbs
        fi
        n=$((n + 1))
    done
done
echo "Submitted $n scan jobs of run ${RUN}_scan_*. Follow with: squeue -u \$USER"
