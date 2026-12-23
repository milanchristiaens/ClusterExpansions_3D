#!/bin/bash
# Submits the quantum Monte Carlo reference, one job per model with several L: MODELS="xxz_d2 heis_af" bash development/hpc/reference/submit_qmc.sh
# The β are those of the models (models.jl) above βc, where references.jl uses them, and for the models whose βc comes from this QMC a few around βc, for the crossing of the Binder cumulant or of L·ρs.
# SET=near: up to about 1.2 βc; SET=high: the betas_high of the models, deep in the ordered phase where the correlation length is short.
set -euo pipefail

# ---------------- settings ----------------
MODELS=${MODELS:?"give the models: tfim_g2, tfim_g3.5, tfim_g4.5, tfim_layer, xxz_d2, heis_af, bh_b or xy_h1.5"}
SET=${SET:-near}
CORES=${CORES:-8}
LS="16_24_32_48"; SWEEPS=40000; THERM=4000
[ "$SET" = high ] && { LS="16_24_32"; SWEEPS=20000; THERM=2000; }
declare -A NEAR=(
    [tfim_g2]="0.235_0.237_0.2385_0.24_0.242_0.245_0.25" [tfim_g3.5]="0.278_0.28_0.2815_0.283_0.285_0.29_0.30" [tfim_g4.5]="0.38_0.382_0.384_0.386_0.39_0.40_0.41"
    [tfim_layer]="0.415_0.418_0.42_0.422_0.4267_0.43_0.4309_0.4368_0.45"
    [xxz_d2]="0.45_0.452_0.454_0.456_0.4658_0.47_0.4722_0.49_0.52" [heis_af]="1.10_1.15_1.25" [bh_b]="0.515_0.525_0.53" [xy_h1.5]="1.13_1.14_1.15_1.16_1.20_1.25_1.35")
declare -A HIGH=([tfim_g2]="0.35_0.45" [tfim_g3.5]="0.42_0.55" [tfim_g4.5]="0.55_0.75" [tfim_layer]="0.60_0.80"
    [xxz_d2]="0.70_0.90" [heis_af]="1.5_2.0" [bh_b]="0.70_0.90" [xy_h1.5]="1.7_2.2")
# ------------------------------------------

for m in $MODELS; do
    [ -n "${NEAR[$m]:-}" ] || { echo "$m has no quantum Monte Carlo reference"; exit 1; }
done
for m in $MODELS; do
    b=${NEAR[$m]}; [ "$SET" = high ] && b=${HIGH[$m]}
    case $m in
        tfim_layer) par="SCRIPT=tfim,G=3.5,JZ=0.5";;
        tfim_*)  par="SCRIPT=tfim,G=${m#tfim_g}";;
        xxz_d2)  par="SCRIPT=xxz,JZ=2.0";;
        heis_af) par="SCRIPT=xxz,JZ=1.0";;
        bh_b)    par="SCRIPT=xxz,JXY=2.0,JZ=0.0";;
        xy_h1.5) par="SCRIPT=xxz,JZ=0.0,H=1.5";;
    esac
    qsub -N "qmc_${m}_$SET" -l nodes=1:ppn=$CORES -v "$par,LS=$LS,BETAS=$b,SWEEPS=$SWEEPS,THERM=$THERM,CORES=$CORES" development/hpc/reference/job_qmc.pbs
done
echo "Submitted. Results in data/reference (tfim3d_qmc.csv, tfim3d_jz0.5_qmc.csv, xxz3d_qmc.csv and xxz3d_field_qmc.csv)"
