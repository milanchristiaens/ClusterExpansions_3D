#!/bin/bash
# The error of the cluster expansion for every P and Δβ, without a cut and without a contraction (check_cluster_expansion.jl), in two jobs:
#   patches+infinite: small open pieces, and the infinite lattice from all connected pieces of at most NMAX_2D or NMAX_3D sites; P goes up to two sites less
#   package: the PEPO of the package in 2D for P = 2 to 5, with the time to make it and the time of one step
set -euo pipefail

# ---------------- settings ----------------
NMAX_2D=${NMAX_2D:-9}
NMAX_3D=${NMAX_3D:-8}
CORES=${CORES:-16}
CORES_PACKAGE=${CORES_PACKAGE:-4}
# ------------------------------------------

RUN=${RUN:-$(date +%Y%m%d_%H%M)}
qsub -N check_ce_infinite -l nodes=1:ppn=$CORES -v "CORES=$CORES,CE_RUN=$RUN,CE_PARTS=patches+infinite,CE_NMAX_2D=$NMAX_2D,CE_NMAX_3D=$NMAX_3D" \
    development/hpc/checks/job_check_cluster_expansion.pbs
qsub -N check_ce_package -l nodes=1:ppn=$CORES_PACKAGE -v "CORES=$CORES_PACKAGE,CE_RUN=$RUN,CE_PARTS=package" development/hpc/checks/job_check_cluster_expansion.pbs
echo "2 jobs, run $RUN"
