# Check of the start of the vbPEPS on the PEPOs of one model: the BP start (the start of run_vbpeps.jl) against random start states after 0 or 1 power steps (cold), the same with the guard (cold_guard),
# 20 power steps without any check (k20), and the warm start from the previous β (warm, cold near βc). Every observation is one row in data/checks/check_vbpeps_starts/<model>/results.csv.
# The start states after power steps are in the PEPO files of the models of START_CHIPEPS (pepos.jl).

basename(dirname(Base.active_project())) == "fast_vbpeps" ||
    error("Run this check in the BetterPEPSKit environment: julia -t 3 --project=development/fast_vbpeps development/checks/vbpeps/check_vbpeps_starts.jl")
using TensorKit, TimerOutputs, Random, LinearAlgebra, JLD2
include(joinpath(@__DIR__, "..", "..", "fast_vbpeps", "fast_bpeps.jl"))
using BetterPEPSKit
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "pepos.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "vbpeps_tools.jl"))

# ======================================================================================================================
# Settings (a Hortense job may pass CE_MODEL, CE_DIMS, CE_CASES, CE_BETAS, CE_CORES and CE_BUDGET_S (per case); those of the optimization are in vbpeps_tools.jl)
# ======================================================================================================================
const MODEL = get(ENV, "CE_MODEL", "tfim_g0")
const M = model_settings(MODEL)
const chienv, chipeps = job_dims((12, 3))
const β_obs = job_betas(M, get(ENV, "CE_BETAS", "compare"))
const CASES = job_cases(["bp", "cold", "cold_guard", "k20", "warm"], ["bp", "cold", "cold_guard", "k20", "warm"])
const CORES = env_override("CE_CORES", s -> parse(Int, s), Threads.nthreads())
const BUDGET_S = env_override("CE_BUDGET_S", s -> parse(Float64, s), default_budget_s(CORES) / 4)
const WARM_WINDOW = 0.09          # warm: a cold start when |β/βc - 1| < WARM_WINDOW, because near βc a warm start stays in the (symmetric) state of the previous β
const SEED_BASE = 1000
const TASK_NAME = "checks/check_vbpeps_starts"
# ======================================================================================================================

function run_case(case, inputs, run)
    names = model_observable_names(M)
    share = BUDGET_S / length(β_obs)
    t_case, state = time(), nothing
    FastBpeps.reset_timer()
    for (i, β) in enumerate(β_obs)
        Random.seed!(SEED_BASE + i)
        allowed = obs_seconds_allowed(BUDGET_S, t_case, length(β_obs) - i + 1; min_s = max(60.0, share / 2), max_s = 2 * share)
        row = (; algorithm = "vbPEPS", run, case, pepo = pepo_name(M), M.D_CE, chi_peps = chipeps, chi_env = chienv, beta = β, obs1_name = names[1], obs2_name = names[2], allowed_s = allowed, budget_s = BUDGET_S, cores = CORES)
        t0 = time()
        try
            guard = case in ("bp", "cold_guard")
            run_start(start, seconds) = ((res, key) = vbpeps_observe(case, inputs[i], chipeps, chienv, start, seconds; guard, fresh_check = case != "k20"); (; res, state = key))
            warm = case == "warm" && state !== nothing && abs(β / M.beta_c - 1) >= WARM_WINDOW
            sel = case == "bp" ? vbpeps_bp_start(run_start, allowed) : case == "k20" ? vbpeps_k20_start(run_start, allowed) : vbpeps_starts(run_start, β, M.beta_c, allowed; warm)
            res, state = sel.kept.res, sel.kept.state
            FastBpeps.copy_state!(case, state)
            converged, check = vbpeps_check_text(res, sel.note)
            m1, m2 = real.(res.m)
            println("OBS $case β = $β: $(names[1]) = $m1, $(names[2]) = $m2, f = $(res.cost), calls = $(res.numfg), $(round(time() - t0; digits = 1)) s, $check")
            append_result(TASK_NAME, M.name; row..., obs1 = m1, obs2 = m2, f = res.cost, iterations = res.numfg, converged, eps_last = res.normgrad, res.timed_out, time_s = time() - t0, check)
        catch err
            @error "OBS $case β = $β failed" exception = (err, catch_backtrace())
            append_result(TASK_NAME, M.name; row..., converged = false, timed_out = false, time_s = time() - t0, check = "ERROR: " * first(sprint(showerror, err), 120))
        end
        GC.gc()
        flush(stdout); flush(stderr)
    end
    return nothing
end

function main()
    BLAS.set_num_threads(1)
    inputs = load_bpeps_tensors(MODEL, β_obs; chipeps, starts = CASES != ["bp"])
    vbpeps_warmup(inputs[1], chipeps, chienv)
    run = get(ENV, "CE_RUN", Libc.strftime("%Y%m%d_%H%M", time()))
    foreach(case -> run_case(case, inputs, run), CASES)
    return nothing
end

main()
