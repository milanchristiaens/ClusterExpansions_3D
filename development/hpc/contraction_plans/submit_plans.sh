#!/bin/bash
# The whole benchmark of the contraction plans: the plans are made first, then they are timed on jobs with different numbers of cores (one job per repeat, so that they run on different nodes).
# bash development/hpc/contraction_plans/submit_plans.sh; results in data/contraction_plans and data/checks/contraction, figures with plot_contraction_plans.jl and plot_contraction_checks.jl
set -euo pipefail

# ---------------- settings ----------------
JOBS=${JOBS:-"4:5 5:3 16:3 64:1"}              # cores:number of repeats
FIRST=${FIRST:-1}                              # the number of the first repeat
RAM=${RAM-5_6_20_80}                          # the RAM budgets that get plans; empty: the plans are already in the plan file
SLICING=${SLICING:-true}                       # the check of the cost of slicing
# ------------------------------------------

DIR=development/hpc/contraction_plans
wait=""
if [ -n "$RAM" ]; then
    id=$(qsub -N plans_find -l walltime=20:00:00 -v "TASK=find,RAM=$RAM" $DIR/job_plans.pbs)
    wait="-W depend=afterok:${id%%.*}"
    echo "plans_find: ${id%%.*}"
fi
for j in $JOBS; do
    cores=${j%:*}
    for (( r = FIRST; r < FIRST + ${j#*:}; r++ )); do
        qsub $wait -N "plans_${cores}cores_$r" -l nodes=1:ppn=$cores -v "TASK=bench,CORES=$cores,REPEAT=$r" $DIR/job_plans.pbs
    done
done
[ "$SLICING" != true ] || qsub development/hpc/checks/job_check_contraction_slicing.pbs
