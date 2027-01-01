#!/bin/bash
# Submits the quantum Monte Carlo reference, one job per model with several L: MODELS="xxz_d2 heis_af" bash development/hpc/reference/submit_qmc.sh
# The β are those of the models (models.jl) above βc, where references.jl uses them, and for the models whose βc comes from this QMC a few around βc, for the crossing of the Binder cumulant or of L·ρs.
# SET=near: up to about 1.2 βc; SET=high: the betas_high of the models, deep in the ordered phase where the correlation length is short;
# SET=fill: the β of the comparison figures that near and high do not have (below βc for the second observable), and L = 64 for the ones closest to βc;
# SET=field: heis_af, bh_b and xy_h1.5 with the field of the models (hx = 2δ), at all β of the figures.
set -euo pipefail

# ---------------- settings ----------------
MODELS=${MODELS:?"give the models: tfim_g2, tfim_g3.5, tfim_g4.5, tfim_layer, xxz_d2, heis_af, bh_b or xy_h1.5"}
SET=${SET:-near}
CORES=${CORES:-8}
LS="16_24_32_48"; SWEEPS=40000; THERM=4000
[ "$SET" = high ] && { LS="16_24_32"; SWEEPS=20000; THERM=2000; }
[ "$SET" = field ] && { LS="32_48_64"; SWEEPS=20000; THERM=2000; }
declare -A NEAR=(
    [tfim_g2]="0.235_0.237_0.2385_0.24_0.242_0.245_0.25" [tfim_g3.5]="0.278_0.28_0.2815_0.283_0.285_0.29_0.30" [tfim_g4.5]="0.38_0.382_0.384_0.386_0.39_0.40_0.41"
    [tfim_layer]="0.415_0.418_0.42_0.422_0.4267_0.43_0.4309_0.4368_0.45"
    [xxz_d2]="0.45_0.452_0.454_0.456_0.4658_0.47_0.4722_0.49_0.52" [heis_af]="1.10_1.15_1.25" [bh_b]="0.515_0.525_0.53" [xy_h1.5]="1.13_1.14_1.15_1.16_1.20_1.25_1.35")
declare -A HIGH=([tfim_g2]="0.35_0.45" [tfim_g3.5]="0.42_0.55" [tfim_g4.5]="0.55_0.75" [tfim_layer]="0.60_0.80"
    [xxz_d2]="0.70_0.90" [heis_af]="1.5_2.0" [bh_b]="0.70_0.90" [xy_h1.5]="1.7_2.2")
# β:L, with a space between the jobs of one model
declare -A FILL=([tfim_g2]="0.26:16_24_32_48 0.24:64" [tfim_g3.5]="0.285:64" [tfim_g4.5]="0.43:24_32_48" [tfim_layer]="0.35_0.36_0.37_0.38_0.39_0.40_0.41:16_24_32"
    [xxz_d2]="0.46:24_32_48_64" [heis_af]="1.07:24_32_48_64" [bh_b]="0.50:24_32_48_64" [xy_h1.5]="0.95_1.00_1.05_1.08_1.10_1.12:16_24_32")
declare -A ORDER_FIELD=([heis_af]="0.86_0.90_0.94_0.98_1.01_1.04_1.07_1.10_1.15_1.25_1.5_2.0" [bh_b]="0.42_0.44_0.45_0.46_0.47_0.48_0.49_0.50_0.515_0.525_0.53_0.70_0.90"
    [xy_h1.5]="0.95_1.00_1.05_1.08_1.10_1.12_1.15_1.20_1.25_1.35_1.7_2.2")
# ------------------------------------------

for m in $MODELS; do
    [ "$SET" != fill ] || [ -n "${FILL[$m]:-}" ] || { echo "$m has QMC at all its β"; exit 1; }
    [ "$SET" != field ] || [ -n "${ORDER_FIELD[$m]:-}" ] || { echo "$m has no field along the order"; exit 1; }
    [ -n "${NEAR[$m]:-}" ] || { echo "$m has no quantum Monte Carlo reference"; exit 1; }
done
for m in $MODELS; do
    jobs=${NEAR[$m]}:$LS
    [ "$SET" = high ] && jobs=${HIGH[$m]}:$LS
    [ "$SET" = fill ] && jobs=${FILL[$m]}
    [ "$SET" = field ] && jobs=${ORDER_FIELD[$m]}:$LS
    case $m in
        tfim_layer) par="SCRIPT=tfim,G=3.5,JZ=0.5";;
        tfim_*)  par="SCRIPT=tfim,G=${m#tfim_g}";;
        xxz_d2)  par="SCRIPT=xxz,JZ=2.0";;
        heis_af) par="SCRIPT=xxz,JZ=1.0";;
        bh_b)    par="SCRIPT=xxz,JXY=2.0,JZ=0.0";;
        xy_h1.5) par="SCRIPT=xxz,JZ=0.0,H=1.5";;
    esac
    [ "$SET" = field ] && par="$par,HX=0.004"
    for j in $jobs; do
        b=${j%:*}; l=${j#*:}
        # never more cores than points (β, L)
        points=$(( $(tr '_' '\n' <<< "$b" | wc -l) * $(tr '_' '\n' <<< "$l" | wc -l) ))
        cores=$(( points < CORES ? points : CORES ))
        qsub -N "qmc_${m}_$SET" -l nodes=1:ppn=$cores -v "$par,LS=$l,BETAS=$b,SWEEPS=$SWEEPS,THERM=$THERM,CORES=$cores" development/hpc/reference/job_qmc.pbs
    done
done
echo "Submitted. Results in data/reference (tfim3d_qmc.csv, tfim3d_jz0.5_qmc.csv, xxz3d_qmc.csv, xxz3d_field_qmc.csv and xxz3d_order_field_qmc.csv)"
