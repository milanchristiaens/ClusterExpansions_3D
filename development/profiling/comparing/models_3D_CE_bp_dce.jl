# BP of the models with PEPOs of a larger D_CE: per model and D_CE we evolve the CE PEPOs to all β of the model (as stage 1, only D_CE changes)
# and append the BP values as case bp_DCE<D> to data/profiling/comparing/models_3D_CE_results.csv.
# The spread over these D_CE shows how far the PEPO of the main runs (D_CE of the model) is from converged.

using TensorKit
using TensorKitTensors
using MPSKit
using PEPSKit
using ClusterExpansions
using LinearAlgebra
using Printf
using JLD2
using TimerOutputs

include(joinpath(@__DIR__, "..", "tools", "timing_io.jl"))
include(joinpath(@__DIR__, "..", "tools", "compare_tools.jl"))
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "pepo_files.jl"))
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "model_pepos.jl"))

# ======================================================================================================================
# Settings (a Hortense job may pass CE_MODELS (names separated by +), CE_BP_DCES (separated by _), CE_COMPARE_RUN, CE_COMPARE_CORES)
# ======================================================================================================================
const RUN_MODELS = split(get(ENV, "CE_MODELS", "tfim_g2+tfim_g3.5+tfim_g4.5+bh_b+bh_a"), '+')   # bh_a last: its PEPOs are the heaviest
const DCES = parse.(Int, split(get(ENV, "CE_BP_DCES", "5_6_7_8"), '_'))
const CORES = parse(Int, get(ENV, "CE_COMPARE_CORES", "4"))
const BP_TOL = 1e-12               # as the BP rows of models_3D_CE_bp_compare.jl
const BP_MAXITER = parse(Int, get(ENV, "CE_BP_MAXITER", "50000"))   # a BP that does not converge stops here and is marked "not converged"
const INIT_SEED = 1
# ======================================================================================================================

function run_model(name, run)
    M = model_settings(name)
    obss = model_observables(M)
    names = model_observable_names(M)
    βs = pepo_betas(M)
    for D in DCES
        t = @elapsed Os = build_model_pepos(merge(M, (; D_CE = D)))
        @info @sprintf("%s: PEPOs at D_CE %d for %d β in %.0f s", name, D, length(βs), t)
        for (i, β) in enumerate(βs)
            t = @elapsed (vals, _, ϵs) = bp_expectation_value(Os[i], obss; init = :random, init_seed = INIT_SEED, maxiter = BP_MAXITER, tol = BP_TOL,
                                                              return_messages = true)
            conv = ϵs[end] < BP_TOL
            println("OBS bp_DCE$D $name β = $β: $(names[1]) = $(real(vals[1])), $(names[2]) = $(real(vals[2])), $(length(ϵs)) iterations, ",
                    "$(conv ? "converged" : "not converged"), $(round(t; digits = 1)) s")
            append_models_row((name, "BP", run, "bp_DCE$D", β, D, 0, 0, names[1], real(vals[1]), names[2], real(vals[2]), length(ϵs), conv, ϵs[end], false, t,
                               CORES, conv ? "ok" : "not converged"))
        end
        Os = nothing
        GC.gc()
        flush(stdout)
    end
    return nothing
end

function main()
    BLAS.set_num_threads(CORES)
    run = basename(compare_run_dir(@__FILE__))
    @info "models $(join(RUN_MODELS, ", ")), D_CE $(DCES), run $run, results $MODELS_RESULTS_PATH"
    for name in RUN_MODELS
        run_model(name, run)
    end
    return nothing
end

main()
