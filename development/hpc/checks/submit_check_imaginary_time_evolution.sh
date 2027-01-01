#!/bin/bash
# Which way of building the PEPO of ρ(β) is best, with the vbPEPS as the only contraction and QMC as the reference: first PART=pilot, then PART=methods with the DIMS we choose from the pilot.
#   models:   METHODS for every model of MODELS, each with its own D_CE, Δβ and (χenv, χpeps) (model_settings below), at all β of the model
#   pilot:    the vbPEPS at one β on the PEPO evolved at D_evolve without a cut, for every set of DIMS
#   methods:  the vbPEPS on the PEPOs of METHODS at D_CE for every Δβ of DBETAS, on the evolved PEPO, and on the PEPO that is cut with the boundary PEPS of the evolved one
# The results go to data/checks/check_imaginary_time_evolution/<model>/results.csv; the figure is plot_imaginary_time_evolution.jl.
set -euo pipefail

# ---------------- settings ----------------
PART=${PART:-}                                    # pilot, methods or models
MODELS=${MODELS:-"tfim_g2 tfim_g3.5 tfim_g4.5 xxz_d2 bh_b heis_af tfim_layer xy_h1.5"}   # only for PART=models
MODEL=${MODEL:-tfim_g4.5}
D_CE=${D_CE:-3}
D_EVOLVE=${D_EVOLVE:-6}                           # that of the model in models.jl
METHODS=${METHODS-"local local_bp bp_t bp_beta"}   # at every Δβ of DBETAS
METHODS_ONE=${METHODS_ONE-""}                     # only at the Δβ of the model; empty: none
REFERENCE=${REFERENCE:-false}                     # true: also the evolved PEPO and the cut vbpeps
DBETA=${DBETA:-0.005}                             # the Δβ of the model in models.jl
DBETAS=${DBETAS-""}                               # the other Δβ; empty: none
BETAS=${BETAS:-0.4_0.55_0.75}
BETAS_DBETA=${BETAS_DBETA:-0.4_0.55}              # the β of the other Δβ
BETA_PILOT=${BETA_PILOT:-0.4}
DIMS=${DIMS:-$([ "$PART" = pilot ] && echo "18_3 18_4" || true)}   # chienv_chipeps: several for the pilot, one for the methods
TOL=${TOL:-1e-6}                                  # the gradient norm where the optimization stops (the tolerance of the gradient itself is a tenth of it)
BUDGET_CORE_H=${BUDGET_CORE_H:-8}                 # at most this per β at D_CE; the evolved PEPO gets three times as much
CORES=${CORES:-3}
CORES_PEPO=${CORES_PEPO:-6}                       # of the PEPO jobs; with another number all of them are threads
AFTER=${AFTER:-}                                  # job ids (separated by :) that the PEPO jobs wait for
# ------------------------------------------

# D_CE, Δβ of the other methods, Δβ of bp_beta and chienv_chipeps of a model for PART=models: the Δβ of models.jl, and the sets where the error of the vbPEPS is small
model_settings() {
    case $1 in
        tfim_g2|tfim_g3.5|tfim_g4.5) echo 3 0.005 0.0025 18_3 ;;
        tfim_layer) echo 3 0.005 0.005 18_3 ;;
        xxz_d2)     echo 3 0.005 0.005 24_4 ;;
        bh_b)       echo 3 0.005 0.005 36_4 ;;
        heis_af)    echo 4 0.01 0.01 36_4 ;;
        xy_h1.5)    echo 3 0.01 0.01 18_3 ;;
        *) echo "no settings for $1" >&2; return 1 ;;
    esac
}

source development/hpc/runs/cores.sh
TASK=checks/check_imaginary_time_evolution
RUN=${RUN:-$(date +%Y%m%d_%H%M)}
n=0
total=0
# pepos method D Δβs β after [dims]: the PEPO files, prints the job id
pepos() {
    local id
    id=$(qsub ${5:+-W depend=afterok:$5} -N "itv_pepos_$1_D$2" -l nodes=1:ppn=$CORES_PEPO -v "MODELS=${MODEL}_D$2,TRUNCATION=$1,CORES=$CORES_PEPO$([ "$CORES_PEPO" = 6 ] || echo ",THREADS=$CORES_PEPO"),DBETAS=${3// /_},BETAS=$4,ONLY_BETAS=true${6:+,DIMS=$6}" development/hpc/runs/job_pepos.pbs)
    echo "${id%%.*}"
}
# vbpeps method D Δβ β dims after [more settings]: one vbPEPS job, sets JOB
vbpeps() {
    local nb hours budget
    nb=$(tr '_' '\n' <<< "$4" | wc -l); [ "$4" = compare ] && nb=12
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
        p=$(pepos local "$D_EVOLVE" "$DBETA" "$BETAS" "$AFTER")
        for d in $DIMS; do vbpeps local "$D_EVOLVE" "$DBETA" "$BETA_PILOT" "$d" "$p" CE_XI=true; done ;;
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
            p=$(pepos local "$D_EVOLVE" "$DBETA" "$BETAS" "$AFTER")
            vbpeps local "$D_EVOLVE" "$DBETA" "$BETAS" "$DIMS" "$p" CE_XI=true
            p=$(pepos vbpeps "$D_CE" "$DBETA" "$BETAS" "$JOB" "$DIMS")
            vbpeps vbpeps "$D_CE" "$DBETA" "$BETAS" "$DIMS" "$p"
        fi ;;
    models)
        for MODEL in $MODELS; do
            settings=$(model_settings "$MODEL"); read -r D_CE db_other db_bp DIMS <<< "$settings"
            CORES=$(vbpeps_cores "$DIMS" "$D_CE")
            for a in $METHODS; do
                # BP(t) is only there for the tfim models with cube symmetry
                [[ $a == bp_t && $MODEL != tfim_g* ]] && continue
                db=$db_other; [[ $a == bp_beta* ]] && db=$db_bp
                p=$(pepos "$a" "$D_CE" "$db" compare "$AFTER")
                vbpeps "$a" "$D_CE" "$db" compare "$DIMS" "$p"
            done
        done ;;
    *) echo 'Choose PART=pilot, PART=methods or PART=models'; exit 1 ;;
esac
echo "Submitted $n vbPEPS jobs of run $RUN and their PEPO jobs, at most $total core hours for the vbPEPS. Follow with: squeue --me"
