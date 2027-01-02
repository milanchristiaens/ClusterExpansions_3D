#!/bin/bash
# Makes the PEPO files, one job per model: MODELS="tfim_g4.5_D3 heis_af_D4" bash development/hpc/runs/submit_pepos.sh
# The method is that of the model (models.jl), or TRUNCATION for all models. BETAS (separated by _, or compare) adds β to those of the model;
# with ONLY_BETAS=true only those are made.
set -euo pipefail

# ---------------- settings ----------------
MODELS=${MODELS:-}
TRUNCATION=${TRUNCATION:-}
DBETAS=${DBETAS:-}                             # other Δβ besides that of the model, for the extrapolation of the vbPEPS, for example "0.0025 0.01"
BETAS=${BETAS:-}
ONLY_BETAS=${ONLY_BETAS:-}                     # true: only BETAS, without the β around βc and the start states of the checks
# ------------------------------------------

source development/hpc/runs/cores.sh
[ -n "$MODELS" ] || { echo 'Choose the models, for example MODELS="tfim_g0 tfim_g4.5_D3"'; exit 1; }
ids=""
for m in $MODELS; do
    dbs=""; [[ -n $DBETAS && $m != tfim_g0 ]] && dbs=",DBETAS=model_${DBETAS// /_}"
    D=${TRUNCATION##*_D}; [ -n "$D" ] && [ "$D" != "$TRUNCATION" ] || { D=9; [[ $m == heis_af* ]] && D=10; }   # the D of the evolution: heis_af 10, the other models at most 9
    c=$(pepo_cores "$D")
    id=$(qsub -N "pepos_$m" -l nodes=1:ppn=$c -v "MODELS=$m${TRUNCATION:+,TRUNCATION=$TRUNCATION}${BETAS:+,BETAS=$BETAS}${ONLY_BETAS:+,ONLY_BETAS=$ONLY_BETAS}$dbs,CORES=$c" development/hpc/runs/job_pepos.pbs)
    ids=${ids:+$ids:}${id%%.*}
done
echo "Submitted. Let the runs wait for these jobs with AFTER=$ids"
