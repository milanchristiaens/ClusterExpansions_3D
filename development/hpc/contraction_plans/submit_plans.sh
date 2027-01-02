#!/bin/bash
# The whole benchmark of the contraction plans: the plans are made first, then the repeats (one job each, so that they run on different nodes), the times against the number of cores and the cost of slicing.
# bash development/hpc/contraction_plans/submit_plans.sh; results in data/contraction_plans and data/checks/contraction, figures with plot_contraction_plans.jl and plot_contraction_checks.jl
set -euo pipefail

# ---------------- settings ----------------
REPEATS=${REPEATS:-"1 2 3 4 5"}
FIND=${FIND:-true}                             # false: the plans are already in the plan file
CORES=${CORES:-true}                           # the times against the number of cores (16 cores)
SLICING=${SLICING:-true}                       # the cost of slicing
# ------------------------------------------

DIR=development/hpc/contraction_plans
wait=""
if [ "$FIND" = true ]; then
    id=$(qsub -N plans_find -l walltime=20:00:00 -v TASK=find $DIR/job_plans.pbs)
    wait="-W depend=afterok:${id%%.*}"
    echo "plans_find: ${id%%.*}"
fi
for r in $REPEATS; do
    qsub $wait -N "plans_$r" -v "TASK=bench,REPEAT=$r" $DIR/job_plans.pbs
done
CHECKS=development/hpc/checks/job_check_contraction.pbs
[ "$CORES" != true ] || qsub $wait -N check_contraction_cores -v CHECK=cores $CHECKS
[ "$SLICING" != true ] || qsub -N check_contraction_slicing -l nodes=1:ppn=4 -v CHECK=slicing $CHECKS
