#!/bin/bash
# Submits check_imaginary_time_evolution.jl, one job per model: every truncation method (trace with several weights) at D_CE 3, 4 and 5 and three Δβ. DCES, METHODS, FACTORS and BETAS are passed on when they are set.
set -euo pipefail

# ---------------- settings ----------------
MODELS=${MODELS:-"tfim_g2 tfim_g3.5 tfim_g4.5 tfim_layer bh_b heis_af xxz_d2 xy_h1.5 bh_a"}
CORES=${CORES:-6}                             # the evolution at D = 8 or 10 needs about 6 GiB
WALLTIME=${WALLTIME:-48:00:00}
# ------------------------------------------

extra=""
for v in DCES METHODS FACTORS BETAS; do [ -n "${!v:-}" ] && extra="$extra,$v=${!v}"; done
n=0
for m in $MODELS; do
    qsub -N "ite_$m" -l nodes=1:ppn=$CORES -l walltime=$WALLTIME -v "MODELS=$m,CORES=$CORES$extra" development/hpc/checks/job_check_imaginary_time_evolution.pbs
    n=$((n + 1))
done
echo "Submitted $n jobs. Follow with: squeue --me"
