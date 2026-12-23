# PEPSKit (Sander's vbPEPS in ClusterExpansions) against BetterPEPSKit (Lander's, fast): the same observations from the same random start state (0 power steps), with their time.
# We run this script once in each environment (julia --project=. and julia --project=development/fast_vbpeps); every observation is one row in
# data/checks/check_vbpeps_implementations/<model>/results.csv, and plot_checks.jl compares the two.

const IN_FAST_ENV = basename(dirname(Base.active_project())) == "fast_vbpeps"
using TensorKit, TimerOutputs, Random, LinearAlgebra, JLD2
if IN_FAST_ENV
    include(joinpath(@__DIR__, "..", "..", "fast_vbpeps", "fast_bpeps.jl"))
    using BetterPEPSKit
else
    using TensorKitTensors, MPSKit, PEPSKit, ClusterExpansions
end
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "pepos.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "vbpeps_tools.jl"))

# ======================================================================================================================
# Settings (a Hortense job may pass CE_MODEL, CE_DIMS, CE_BETAS, CE_CORES and CE_BUDGET_S)
# ======================================================================================================================
const MODEL = get(ENV, "CE_MODEL", "tfim_g0")
const M = model_settings(MODEL)
const chienv, chipeps = job_dims((14, 2))
const β_obs = job_betas(M, get(ENV, "CE_BETAS", "0.15_0.21_0.22_0.225_0.23_0.24_0.25"))
const CORES = env_override("CE_CORES", s -> parse(Int, s), Threads.nthreads())
const BUDGET_S = env_override("CE_BUDGET_S", s -> parse(Float64, s), 4200.0)
const START = 0
const CASE = IN_FAST_ENV ? "betterpepskit" : "pepskit"
const SEED_BASE = 1000
# ======================================================================================================================

function main()
    BLAS.set_num_threads(1)
    names = model_observable_names(M)
    inputs = IN_FAST_ENV ? load_bpeps_tensors(MODEL, β_obs; chipeps, starts = true) : load_pepos(MODEL, β_obs)
    observe(i, seconds) = IN_FAST_ENV ? first(vbpeps_observe(CASE, inputs[i], chipeps, chienv, START, seconds)) :
                          vbpeps_observe_pepskit(inputs[i], model_observables(M), chipeps, chienv, START, psi0_seed(β_obs[i], M.dbeta), seconds)
    observe(1, 1.0)               # compilation, not measured
    run = get(ENV, "CE_RUN", Libc.strftime("%Y%m%d_%H%M", time()))
    for (i, β) in enumerate(β_obs)
        Random.seed!(SEED_BASE + i)
        allowed = 2 * BUDGET_S / length(β_obs)
        t = @elapsed res = observe(i, allowed)
        note = "start k$START (Δf $(round(abs(res.f_fresh - res.cost); sigdigits = 2)))" * (abs(res.f_fresh - res.cost) <= VBPEPS_CHECK_TOL ? "" : "; fresh-f check failed")
        converged, check = vbpeps_check_text(res, note)
        println("OBS $CASE β = $β: $(names[1]) = $(real(res.m[1])), f = $(res.cost), calls = $(res.numfg), $(round(t; digits = 1)) s, $check")
        append_result("checks/check_vbpeps_implementations", M.name; algorithm = "vbPEPS", run, case = CASE, pepo = pepo_name(M), M.D_CE, chi_peps = chipeps, chi_env = chienv, beta = β, obs1_name = names[1],
                      obs1 = real(res.m[1]), obs2_name = names[2], obs2 = real(res.m[2]), f = res.cost, iterations = res.numfg, converged, eps_last = res.normgrad, res.timed_out, allowed_s = allowed,
                      budget_s = BUDGET_S, time_s = t, cores = CORES, check)
        GC.gc()
        flush(stdout)
    end
    return nothing
end

main()
