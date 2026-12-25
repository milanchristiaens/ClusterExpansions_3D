#!/bin/bash
# Which way of building the PEPO of ρ(β) is best, with the vbPEPS as the only contraction and QMC as the reference: first PART=pilot, then PART=methods with the DIMS we choose from the pilot.
#   pilot:    the vbPEPS at one β on the PEPO evolved at D_evolve without a cut, for every set of DIMS
#   methods:  the vbPEPS on the PEPOs of METHODS at D_CE for every Δβ of DBETAS, on the evolved PEPO, and on the PEPO that is cut with the boundary PEPS of the evolved one
# The results go to data/checks/check_imaginary_time_evolution_vbpeps/<model>/results.csv; the figure is plot_imaginary_time_evolution_vbpeps.jl.
set -euo pipefail

# ---------------- settings ----------------
PART=${PART:-}                                    # pilot or methods
MODEL=${MODEL:-tfim_g4.5}
D_CE=${D_CE:-3}
D_EVOLVE=${D_EVOLVE:-6}                           # that of the model in models.jl
METHODS=${METHODS:-"step once uniform octant"}    # at every Δβ of DBETAS
METHODS_ONE=${METHODS_ONE:-"double"}              # only at the Δβ of the model
REFERENCE=${REFERENCE:-true}                      # false: without the evolved PEPO and the cut vbpeps
DBETA=${DBETA:-0.005}                             # the Δβ of the model in models.jl
DBETAS=${DBETAS:-"0.0025 0.01"}                   # the other Δβ
BETAS=${BETAS:-0.34_0.4_0.45_0.55}
BETAS_DBETA=${BETAS_DBETA:-0.4_0.55}              # the β of the other Δβ
BETA_PILOT=${BETA_PILOT:-0.4}
DIMS=${DIMS:-$([ "$PART" = pilot ] && echo "18_3 18_4" || true)}   # chienv_chipeps: several for the pilot, one for the methods
TOL=${TOL:-1e-6}                                  # the gradient norm where the optimization stops (the tolerance of the gradient itself is a tenth of it)
BUDGET_CORE_H=${BUDGET_CORE_H:-8}                 # at most this per β at D_CE; the evolved PEPO gets three times as much
CORES=${CORES:-4}
AFTER=${AFTER:-}                                  # job ids (separated by :) that the PEPO jobs wait for
# ------------------------------------------

TASK=checks/check_imaginary_time_evolution_vbpeps
RUN=${RUN:-$(date +%Y%m%d_%H%M)}
n=0
total=0
# pepos method D Δβs β after [dims]: the PEPO files, prints the job id
pepos() {
    local id
    id=$(qsub ${5:+-W depend=afterok:$5} -N "itv_pepos_$1_D$2" -v "MODELS=${MODEL}_D$2,TRUNCATION=$1,DBETAS=${3// /_},BETAS=$4,ONLY_BETAS=true${6:+,DIMS=$6}" development/hpc/runs/job_pepos.pbs)
    echo "${id%%.*}"
}
# vbpeps method D Δβ β dims after [more settings]: one vbPEPS job, sets JOB
vbpeps() {
    local nb hours budget
    nb=$(tr '_' '\n' <<< "$4" | wc -l)
    hours=$BUDGET_CORE_H; [ "$2" = "$D_CE" ] || hours=$((3 * BUDGET_CORE_H))
    budget=$((nb * hours * 3600 / CORES))
    JOB=$(qsub -W depend=afterok:$6 -N "itv_$1_D$2_$3_$5" -l nodes=1:ppn=$CORES -l walltime=$((budget * 3 / 2 / 3600 + 3)):00:00 \
        -v "CE_TASK=$TASK,CE_MODEL=${MODEL}_D$2,CE_PEPO_TRUNCATION=$1,CE_PEPO_DBETA=$3,CE_DIMS=$5,CE_BETAS=$4,CE_RUN=$RUN,CE_CORES=$CORES,CE_BUDGET_S=$budget,CE_OPTIMIZER_TOL=$TOL,CE_GRADIENT_TOL=$(awk -v t="$TOL" 'BEGIN { printf "%g", t / 10 }'),CE_MAXITER=2000,CE_BOUNDARY_MAXITER=200${7:+,$7}" \
        development/hpc/runs/job_vbpeps.pbs)
    JOB=${JOB%%.*}
    n=$((n + 1)); total=$((total + nb * hours))
}

case $PART in
    pilot)
        p=$(pepos step "$D_EVOLVE" "$DBETA" "$BETAS" "$AFTER")
        for d in $DIMS; do vbpeps step "$D_EVOLVE" "$DBETA" "$BETA_PILOT" "$d" "$p" CE_XI=true; done ;;
    methods)
        [ "$(wc -w <<< "$DIMS")" = 1 ] || { echo 'Give the DIMS that we choose from the pilot, for example DIMS=18_3'; exit 1; }
        for a in $METHODS $METHODS_ONE; do
            dbs=$DBETA; [[ " $METHODS_ONE " == *" $a "* ]] || dbs="$DBETA $DBETAS"
            p=$(pepos "$a" "$D_CE" "$dbs" "$BETAS" "$AFTER")
            for db in $dbs; do
                b=$BETAS; [ "$db" = "$DBETA" ] || b=$BETAS_DBETA
                vbpeps "$a" "$D_CE" "$db" "$b" "$DIMS" "$p"
            done
        done
        if [ "$REFERENCE" = true ]; then
            p=$(pepos step "$D_EVOLVE" "$DBETA" "$BETAS" "$AFTER")
            vbpeps step "$D_EVOLVE" "$DBETA" "$BETAS" "$DIMS" "$p" CE_XI=true
            p=$(pepos vbpeps "$D_CE" "$DBETA" "$BETAS" "$JOB" "$DIMS")
            vbpeps vbpeps "$D_CE" "$DBETA" "$BETAS" "$DIMS" "$p"
        fi ;;
    *) echo 'Choose PART=pilot or PART=methods'; exit 1 ;;
esac
echo "Submitted $n vbPEPS jobs of run $RUN and their PEPO jobs, at most $total core hours for the vbPEPS. Follow with: squeue --me"
