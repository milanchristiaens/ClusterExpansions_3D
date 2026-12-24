#!/bin/bash
# Makes the PEPO files, one job per model: MODELS="tfim_g4.5_D3 heis_af_D4" bash development/hpc/runs/submit_pepos.sh
# The method and Δβ are those of PEPO_CHOICE (models.jl), or TRUNCATION for all models. BETAS (separated by _) adds β to those of the model.
set -euo pipefail

# ---------------- settings ----------------
MODELS=${MODELS:-}
TRUNCATION=${TRUNCATION:-}
BETAS=${BETAS:-}
# ------------------------------------------

[ -n "$MODELS" ] || { echo 'Choose the models, for example MODELS="tfim_g0 tfim_g4.5_D3"'; exit 1; }
ids=""
for m in $MODELS; do
    id=$(qsub -N "pepos_$m" -v "MODELS=$m${TRUNCATION:+,TRUNCATION=$TRUNCATION}${BETAS:+,BETAS=$BETAS}" development/hpc/runs/job_pepos.pbs)
    ids=${ids:+$ids:}${id%%.*}
done
echo "Submitted. Let the runs wait for these jobs with AFTER=$ids"
