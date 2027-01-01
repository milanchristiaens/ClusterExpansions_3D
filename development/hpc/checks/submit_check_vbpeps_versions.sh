#!/bin/bash
# The variants of the vbPEPS (check_vbpeps_versions.jl), one job per variant and set. Random start states come from a short job before them.
#   PART=versions: sander, lander, lander_bp and ours
#   PART=term:     ours with the extra term of the gradient (ours itself comes from PART=versions)
#   PART=starts:   ours from other start states, for tfim_g0 (ours itself comes from PART=versions) and bh_b
# PILOT=true: one β and one seed at (8,2), to see that every variant runs.
set -euo pipefail

# ---------------- settings ----------------
PART=${PART:-versions}
PILOT=${PILOT:-false}
CORES=${CORES:-3}                               # the same for all variants
WARMUP_H=${WARMUP_H:-2}                         # for the compilation
STARTS="start_k0 start_k1 start_k20 start_nishino start_ones"
case $PART in
    versions) MODELS=${MODELS:-tfim_g0}          SETS=${SETS:-"12_2 12_4 27_3"} SEEDS=${SEEDS:-5} ;;
    term)     MODELS=${MODELS:-tfim_g0}          SETS=${SETS:-"12_2 12_4"}      SEEDS=${SEEDS:-3} ;;
    starts)   MODELS=${MODELS:-"tfim_g0 bh_b"}   SETS=${SETS:-12_4}             SEEDS=${SEEDS:-5} ;;
    *) echo "PART is versions, term or starts"; exit 1 ;;
esac
variants() {
    case $PART in
        versions) echo sander lander lander_bp ours ;;
        term)     echo ours_term ;;
        starts)   [ "$1" = tfim_g0 ] && echo "$STARTS" || echo "ours $STARTS" ;;
    esac
}
model_betas() {
    case $1 in
        tfim_g0) echo 0.2_0.21_0.215_0.22_0.2225_0.225_0.23_0.25 ;;
        bh_b)    echo 0.44_0.46_0.48_0.49_0.5_0.515_0.53_0.7 ;;
        *) echo "no beta for $1" >&2; return 1 ;;
    esac
}
# time limit of one run (s)
max_seconds() { case $1 in 27_3) echo 3600 ;; 8_2) echo 600 ;; *) echo 1200 ;; esac; }
# ------------------------------------------
[ "$PILOT" = true ] && { SETS=8_2; SEEDS=1; }

RUN=${RUN:-$(date +%Y%m%d_%H%M)}
n=0 total=0
for model in $MODELS; do
    betas=${BETAS:-$(model_betas "$model")}
    [ "$PILOT" = true ] && betas=${betas##*_}
    n_betas=$(echo "$betas" | tr '_' '\n' | wc -l)
    for set in $SETS; do
        seconds=$(max_seconds "$set")
        # the limit, and a quarter more for runs that end after it
        hours=$(( n_betas * SEEDS * seconds * 5 / 4 / 3600 + 1 + WARMUP_H ))
        common="CHECK=versions,CE_PART=$PART,CE_RUN=$RUN,CE_MODEL=$model,CE_DIMS=$set,CE_BETAS=$betas,CE_SEEDS=$SEEDS,CE_MAX_SECONDS=$seconds,CE_CORES=$CORES"
        starts=""
        if [ "$PART" != term ]; then
            starts=$(qsub -N "versions_starts_${model}_$set" -l nodes=1:ppn=$CORES -l walltime=2:00:00 \
                -v "$common,IMPL=pepskit,CE_VERSION=starts,CE_POWER_STEPS=$([ "$PART" = starts ] && echo 0_1_20 || echo 20)" development/hpc/checks/job_check_vbpeps.pbs)
        fi
        for v in $(variants "$model"); do
            after="" impl=betterpepskit
            case $v in sander|lander|start_k*) after=$starts ;; esac
            [ "$v" = sander ] && impl=pepskit
            qsub ${after:+-W depend=afterok:$after} -N "versions_${v}_${model}_$set" -l nodes=1:ppn=$CORES -l walltime=$hours:00:00 \
                -v "$common,IMPL=$impl,CE_VERSION=$v" development/hpc/checks/job_check_vbpeps.pbs
            n=$((n + 1)) total=$((total + n_betas * SEEDS * seconds * CORES))
        done
    done
done
echo "Submitted $n jobs of run $RUN, at most $((total / 3600)) core hours without the compilation. Follow with: squeue --me"
