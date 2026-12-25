#!/bin/bash
# The scan of the exponent P of the :svd or :oblique projectors (check_ctmrg3d_exponent.jl), one job per model: MODELS="tfim_g0 tfim_g4.5_D3" bash development/hpc/checks/submit_check_exponent.sh
set -euo pipefail

# ---------------- settings ----------------
MODELS=${MODELS:-tfim_g0}
DIMS=${DIMS:-12_4}
PROJECTORS=${PROJECTORS:-svd}                   # svd or oblique
CLASS=${CLASS:-false}                          # true: class projectors
EXPONENTS=${EXPONENTS:-0.0_0.05_0.1_0.15_0.2_0.3_0.5_1.0_Inf}
BETAS=${BETAS:-}                               # empty: the β of the model
CORES=${CORES:-4}
CORE_H_PER_EXPONENT=${CORE_H_PER_EXPONENT:-12}
TRUNCATION=${TRUNCATION:-}
AFTER=${AFTER:-}
# ------------------------------------------

for m in $MODELS; do
    qsub ${AFTER:+-W depend=afterok:$AFTER} -N "pscan_${PROJECTORS}_${CLASS}_$m" -l nodes=1:ppn=$CORES -l walltime=30:00:00 \
        -v "CHECK=exponent,CORES=$CORES,CE_CHECK_MODEL=$m,CE_CHECK_DIMS=$DIMS,CE_CHECK_PROJECTORS=$PROJECTORS,CE_CHECK_CLASS=$CLASS,CE_CHECK_EXPONENTS=$EXPONENTS,CE_CHECK_BUDGET_S=$(( CORE_H_PER_EXPONENT * 3600 / CORES ))${BETAS:+,CE_CHECK_BETAS=$BETAS}${TRUNCATION:+,CE_PEPO_TRUNCATION=$TRUNCATION}" \
        development/hpc/checks/job_check_ctmrg3d.pbs
done
echo "Submitted. Follow with: squeue --me"
