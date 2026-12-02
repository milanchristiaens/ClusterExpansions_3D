#!/bin/bash
# Submits the two checks before the next model and Ising runs: the PEPO at high β (check_pepo_high_beta.jl) and the boundary CTMRG of vbPEPS
# at Ising β 0.225, once with boundary_maxiter 300 and once with 100, both logging the error of every boundary CTMRG iteration.
set -euo pipefail

# ---------------- settings ----------------
PEPO_POINTS="3.5:0.55+4.5:0.75"                # g:β of the PEPO check
PEPO_DS="3_4_5"                                # D_CE of the evolved PEPOs; D_HIGH is the largest, truncated to 3 at the end
VBPEPS_DIMS=24_5_2                             # the top set of the big compare
VBPEPS_BETA=0.225
BOUNDARY_MAXITERS="300 100"
BUDGET_S=10800                                 # per test, on 3 cores
WALLTIME_VBPEPS=05:00:00
# ------------------------------------------

RUN=$(date +%Y%m%d_%H%M)
qsub -v "POINTS=$PEPO_POINTS,DS=$PEPO_DS,D_HIGH=${PEPO_DS##*_}" development/hpc/job_check_pepo_high_beta.pbs
for n in $BOUNDARY_MAXITERS; do
    qsub -N "bnd_$n" -l nodes=1:ppn=3 -l walltime=$WALLTIME_VBPEPS \
        -v "PROFILE=pilot,IMPL=betterpepskit,CORES=3,CASE=false_cold,DIMS=$VBPEPS_DIMS,RUN=${RUN}_bndtest_$n,CE_COMPARE_PEPO=exact,CE_COMPARE_BETAS=$VBPEPS_BETA,CE_COMPARE_MAXITER=1000,CE_COMPARE_BUDGET_S=$BUDGET_S,CE_COMPARE_BOUNDARY_MAXITER=$n,CE_COMPARE_BOUNDARY_VERBOSITY=3" \
        development/hpc/job_vbpeps_compare.pbs
done
echo "Submitted run ${RUN}_bndtest_*. Follow with: squeue -u \$USER ; grep -h OBS bnd_*.o* ; cat pepo_high_beta.o*"
