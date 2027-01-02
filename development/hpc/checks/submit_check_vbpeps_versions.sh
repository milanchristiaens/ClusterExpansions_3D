#!/bin/bash
# The variants of the vbPEPS (check_vbpeps_versions.jl), one job per variant and set. Random start states come from a short job before them.
#   PART=versions: sander, lander, lander_bp and ours
#   PART=term:     ours with the extra term of the gradient (ours itself comes from PART=versions)
#   PART=starts:   ours from other start states, for tfim_g0 (ours itself comes from PART=versions) and bh_b
# MODELS=ising_tri (stacked triangular planes, no C4v symmetry): PART=term runs ours with and without the term at several chienv, PART=versions the versions with the term and ours without it, at one set.
# Its PEPO file and its Monte Carlo reference come from two short jobs before them, if they are not there yet.
# PILOT=true: one β and one seed at (8,2), to see that every variant runs.
set -euo pipefail

# ---------------- settings ----------------
PART=${PART:-versions}
PILOT=${PILOT:-false}
CORES=${CORES:-3}                               # the same for all variants
WARMUP_H=${WARMUP_H:-2}                         # for the compilation
WARMUP_SANDER_TERM_H=${WARMUP_SANDER_TERM_H:-10}   # PEPSKit compiles the derivative of the CTMRG in hours
STARTS="start_k0 start_k1 start_k20 start_nishino start_ones"
case $PART in
    versions) MODELS=${MODELS:-tfim_g0}        ;;
    term)     MODELS=${MODELS:-tfim_g0}        ;;
    starts)   MODELS=${MODELS:-"tfim_g0 bh_b"} ;;
    *) echo "PART is versions, term or starts"; exit 1 ;;
esac
model_sets() {
    case $1,$PART in
        ising_tri,versions) echo 16_3 ;;
        ising_tri,term)     echo 8_3 12_3 16_3 24_3 32_3 ;;
        *,versions)         echo 12_2 12_4 27_3 16_5 ;;
        *,term)             echo 12_2 12_4 ;;
        *,starts)           echo 12_4 ;;
    esac
}
model_seeds() { [ "$PART" = term ] && echo 3 || echo 5; }
variants() {
    case $1,$PART in
        ising_tri,versions) echo sander_term lander_term ours_term ours ;;
        ising_tri,term)     echo ours ours_term ;;
        *,versions)     echo sander lander lander_bp ours ;;
        *,term)         echo ours_term ;;
        tfim_g0,starts) echo "$STARTS" ;;
        *,starts)       echo "ours $STARTS" ;;
    esac
}
model_betas() {
    case $1 in
        tfim_g0) echo 0.2_0.21_0.215_0.22_0.2225_0.225_0.23_0.25 ;;
        bh_b)    echo 0.44_0.46_0.48_0.49_0.5_0.515_0.53_0.7 ;;
        ising_tri) echo 0.158_0.163_0.165_0.175 ;;
        *) echo "no beta for $1" >&2; return 1 ;;
    esac
}
# time limit of one run (s)
max_seconds() { case $1 in 20_5|24_5) echo 14400 ;; 16_5) echo 7200 ;; 27_3|24_3|32_3) echo 3600 ;; 8_2) echo 600 ;; *) echo 1200 ;; esac; }
MAX_RUN_H=60                                    # the β of a variant are divided over several jobs when its runs can take longer than this together (a job has at most 72 hours)
# ------------------------------------------

RUN=${RUN:-$(date +%Y%m%d_%H%M)}
JOB=development/hpc/checks/job_check_vbpeps.pbs
n=0 total=0
for model in $MODELS; do
    betas=${BETAS:-$(model_betas "$model")} sets=${SETS:-$(model_sets "$model")} seeds=${SEEDS:-$(model_seeds)} first=""
    [ "$PILOT" = true ] && { sets=8_2; seeds=1; betas=${betas##*_}; }
    if [ "$model" = ising_tri ]; then
        if [ ! -f data/pepos/ising_tri/D2_exact.jld2 ]; then
            first=$(qsub -N pepos_ising_tri -l nodes=1:ppn=2 -l walltime=2:00:00 -v "MODELS=ising_tri,CORES=2,THREADS=2" development/hpc/runs/job_pepos.pbs)
            first=${first%%.*}
        fi
        if [ "$PILOT" != true ] && [ ! -f data/reference/ising3d_jd1.0_mc.csv ]; then
            qsub -N mc_ising_tri -l walltime=24:00:00 -v "MC_JD=1,MC_LS=32_64_96,MC_BETAS=$(model_betas ising_tri)" development/hpc/reference/job_mc.pbs
        fi
    fi
    n_betas=$(echo "$betas" | tr '_' '\n' | wc -l)
    for set in $sets; do
        seconds=$(max_seconds "$set")
        common="CHECK=versions,CE_PART=$PART,CE_RUN=$RUN,CE_MODEL=$model,CE_DIMS=$set,CE_SEEDS=$seeds,CE_MAX_SECONDS=$seconds,CE_CORES=$CORES"
        starts=""
        if [ "$PART" != term ]; then
            starts=$(qsub -N "versions_starts_${model}_$set" -l nodes=1:ppn=$CORES -l walltime=2:00:00 \
                -v "$common,CE_BETAS=$betas,IMPL=pepskit,CE_VERSION=starts,CE_POWER_STEPS=$([ "$PART" = starts ] && echo 0_1_20 || echo 20)" $JOB)
            starts=${starts%%.*}
        fi
        # the limit, and a quarter more for runs that end after it
        run_s=$(( seeds * seconds * 5 / 4 ))
        parts=$(( (n_betas * run_s + MAX_RUN_H * 3600 - 1) / (MAX_RUN_H * 3600) ))
        for v in $(variants "$model"); do
            after=$first impl=betterpepskit warmup=$WARMUP_H
            case $v in sander*|lander|lander_term|start_k*) after=${first:+$first:}$starts ;; esac
            case $v in sander*) impl=pepskit ;; esac
            [ "$v" = sander_term ] && warmup=$WARMUP_SANDER_TERM_H
            for part in $(seq 1 $parts); do
                # every part takes each parts-th β
                some=$(echo "$betas" | tr '_' '\n' | awk -v i=$part -v n=$parts 'NR % n == i % n' | paste -sd_)
                n_some=$(echo "$some" | tr '_' '\n' | wc -l)
                qsub ${after:+-W depend=afterok:$after} -N "versions_${v}_${model}_$set$([ $parts -eq 1 ] || echo "_$part")" -l nodes=1:ppn=$CORES \
                    -l walltime=$(( n_some * run_s / 3600 + 1 + warmup )):00:00 -v "$common,CE_BETAS=$some,IMPL=$impl,CE_VERSION=$v" $JOB
                n=$((n + 1)) total=$((total + n_some * seeds * seconds * CORES))
            done
        done
    done
done
echo "Submitted $n jobs of run $RUN, at most $((total / 3600)) core hours without the compilation. Follow with: squeue --me"
