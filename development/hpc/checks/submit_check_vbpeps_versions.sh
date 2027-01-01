#!/bin/bash
# The comparison of the versions of the vbPEPS (check_vbpeps_versions.jl): per set one short job for the start states, and then one job per version.
# PILOT=true: one β and one seed at (8,2), to see that every version runs.
set -euo pipefail

# ---------------- settings ----------------
PILOT=${PILOT:-false}
SETS=${SETS:-"12_2 12_4 27_3"}                  # chienv_chipeps
VERSIONS=${VERSIONS:-"sander lander lander_bp ours"}
BETAS=${BETAS:-0.2_0.21_0.215_0.22_0.2225_0.225_0.23_0.25}
SEEDS=${SEEDS:-5}
CORES=${CORES:-3}                               # the same for all versions
WARMUP_H=${WARMUP_H:-2}                         # for the compilation
# time limit of one run (s)
max_seconds() { case $1 in 27_3) echo 3600 ;; 8_2) echo 600 ;; *) echo 1200 ;; esac; }
# ------------------------------------------
[ "$PILOT" = true ] && { SETS=8_2; BETAS=0.25; SEEDS=1; }

RUN=${RUN:-$(date +%Y%m%d_%H%M)}
n_betas=$(echo "$BETAS" | tr '_' '\n' | wc -l)
n=0 total=0
for set in $SETS; do
    seconds=$(max_seconds "$set")
    # the limit, and a quarter more for runs that end after it
    hours=$(( n_betas * SEEDS * seconds * 5 / 4 / 3600 + 1 + WARMUP_H ))
    common="CHECK=versions,CE_RUN=$RUN,CE_DIMS=$set,CE_BETAS=$BETAS,CE_SEEDS=$SEEDS,CE_MAX_SECONDS=$seconds,CE_CORES=$CORES"
    starts=$(qsub -N "versions_starts_$set" -l nodes=1:ppn=$CORES -l walltime=2:00:00 -v "$common,IMPL=pepskit,CE_VERSION=starts" development/hpc/checks/job_check_vbpeps.pbs)
    for v in $VERSIONS; do
        after="" impl=betterpepskit
        case $v in sander|lander) after=$starts ;; esac
        [ "$v" = sander ] && impl=pepskit
        qsub ${after:+-W depend=afterok:$after} -N "versions_${v}_$set" -l nodes=1:ppn=$CORES -l walltime=$hours:00:00 \
            -v "$common,IMPL=$impl,CE_VERSION=$v" development/hpc/checks/job_check_vbpeps.pbs
        n=$((n + 1)) total=$((total + n_betas * SEEDS * seconds * CORES))
    done
done
echo "Submitted $n jobs of run $RUN, at most $((total / 3600)) core hours without the compilation. Follow with: squeue --me"
