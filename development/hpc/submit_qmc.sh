#!/bin/bash
# Submits the QMC reference of the transverse-field Ising model (tfim_3d_qmc.jl): one job per g, several L.
# The β lie close to the QMC βc (0.2385, 0.2826, 0.3845): the β of the models there and denser points for the Binder crossings and the L dependence of |m|.
set -euo pipefail

# ---------------- settings ----------------
LS="16_24_32_48"
SWEEPS=40000
THERM=4000
CORES=8
# g:β list
JOBS="2.0:0.235_0.237_0.2385_0.24_0.242_0.245_0.25 3.5:0.278_0.28_0.2815_0.283_0.285_0.29_0.30 4.5:0.38_0.382_0.384_0.386_0.39_0.40_0.41"
# ------------------------------------------

for j in $JOBS; do
    g=${j%%:*}; b=${j#*:}
    qsub -N "qmc_g$g" -l nodes=1:ppn=$CORES -v "G=$g,LS=$LS,BETAS=$b,SWEEPS=$SWEEPS,THERM=$THERM,CORES=$CORES" development/hpc/job_qmc.pbs
done
echo "Submitted. Results in data/reference/tfim3d_qmc.csv"
