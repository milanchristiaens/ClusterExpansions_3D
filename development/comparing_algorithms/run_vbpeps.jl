# vbPEPS (variational boundary PEPS) for one model of models.jl at one (χenv, χpeps): at every β one optimization from the BP start with fixed environments, on the PEPOs of the PEPO file.
# Every observation is one row in data/<task>/<model>/results.csv. It runs with BetterPEPSKit (julia --project=development/fast_vbpeps).
# With CE_XI = true we also save the correlation length of the boundary and the final states, for the extrapolation to infinite bond dimensions.

using TensorKit, TimerOutputs, Random, LinearAlgebra, JLD2
include(joinpath(@__DIR__, "..", "fast_vbpeps", "fast_bpeps.jl"))
using BetterPEPSKit
include(joinpath(@__DIR__, "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "initial_pepos", "pepos.jl"))
include(joinpath(@__DIR__, "..", "tools", "runs", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "tools", "runs", "timing_io.jl"))
include(joinpath(@__DIR__, "..", "tools", "runs", "pepo_cost.jl"))
include(joinpath(@__DIR__, "..", "tools", "runs", "vbpeps_tools.jl"))

# ======================================================================================================================
# Settings (a job passes CE_MODEL, CE_DIMS, CE_BETAS, CE_BETAS_PART, CE_RUN, CE_TASK, CE_CORES, CE_BUDGET_S, CE_MAX_OBS_FACTOR and CE_XI; those of the optimization are in vbpeps_tools.jl)
# ======================================================================================================================
const MODEL = get(ENV, "CE_MODEL", "tfim_g0")
const M = model_settings(MODEL)
const chienv, chipeps = job_dims((12, 3))                                       # χenv ≥ 0.64 χpeps²
const β_obs = job_betas(M, get(ENV, "CE_BETAS", "compare"))                     # compare, near, high or a list (models.jl)
const CASE = "vbpeps_bp"
const CORES = env_override("CE_CORES", s -> parse(Int, s), Threads.nthreads())  # one Julia thread per core, 1 BLAS thread each
const BUDGET_S = contraction_budget_s(env_override("CE_BUDGET_S", s -> parse(Float64, s), default_budget_s(CORES)), CORES, M.name, M.D_CE, pepo_name(M), β_obs)
# one β gets between MIN_OBS_FACTOR and MAX_OBS_FACTOR times its equal share of the budget (near βc we need more time than elsewhere)
const MAX_OBS_FACTOR = env_override("CE_MAX_OBS_FACTOR", s -> parse(Float64, s), 2.0)
const MIN_OBS_FACTOR = 0.5
const XI = get(ENV, "CE_XI", "false") == "true"
const SEED_BASE = 1000
# ======================================================================================================================

# ξ = -1/ln|λ2| and δ = ln|λ2/λ3| of a spectrum λ (normalized, λ[1] = 1)
xi_delta(λ) = (-1 / log(abs(λ[2])), length(λ) > 2 ? log(abs(λ[2]) / abs(λ[3])) : NaN)
function xi_columns(res)
    (ξ2, δ2), (ξ3, δ3) = xi_delta(res.λ2), xi_delta(res.λ3)
    return (; xi_psipsi = ξ2, delta_psipsi = δ2, xi_psiOpsi = ξ3, delta_psiOpsi = δ3, lambda_psipsi = res.λ2, lambda_psiOpsi = res.λ3)
end

function main()
    BLAS.set_num_threads(1)
    outdir = run_dir(TASK, M.name)
    names = model_observable_names(M)
    inputs = load_bpeps_tensors(MODEL, β_obs)
    open(io -> println(io, "vbPEPS $MODEL ($M), PEPO $(pepo_name(M)), (χenv, χpeps, D_CE) = ($chienv, $chipeps, $(M.D_CE)), β = $β_obs, budget $BUDGET_S s on $CORES cores, XI = $XI, GUARD_EVERY = $GUARD_EVERY, ",
                       "BP_START_NOISE = $BP_START_NOISE, VBPEPS_KWARGS = $VBPEPS_KWARGS, Julia $VERSION, host $(gethostname())"), joinpath(outdir, "settings.txt"), "a")
    @info "$MODEL: PEPOs of $(pepo_file(MODEL)), (χenv, χpeps) = ($chienv, $chipeps), run folder $outdir"
    vbpeps_warmup(inputs[1], chipeps, chienv)
    FastBpeps.reset_timer()
    share = BUDGET_S / length(β_obs)
    t_case = time()
    for (i, β) in enumerate(β_obs)
        Random.seed!(SEED_BASE + i)
        allowed = obs_seconds_allowed(BUDGET_S, t_case, length(β_obs) - i + 1; min_s = max(60.0, MIN_OBS_FACTOR * share), max_s = MAX_OBS_FACTOR * share)
        row = (; algorithm = "vbPEPS", run = basename(outdir), case = CASE, pepo = pepo_name(M), M.D_CE, chi_peps = chipeps, chi_env = chienv, beta = β, obs1_name = names[1], obs2_name = names[2],
                 allowed_s = allowed, budget_s = BUDGET_S, cores = CORES)
        t0 = time()
        try
            run_start(start, seconds) = ((res, state) = vbpeps_observe(CASE, inputs[i], chipeps, chienv, start, seconds; guard = true, spectra = XI); (; res, state))
            sel = vbpeps_bp_start(run_start, allowed)
            res, dt = sel.kept.res, time() - t0
            m1, m2 = real.(res.m)
            converged, check = vbpeps_check_text(res, sel.note)
            M.exact && (check *= check_f(β, res.cost) * check_m(β, m1))
            println("OBS $CASE β = $β: $(names[1]) = $m1, $(names[2]) = $m2, f = $(res.cost), calls = $(res.numfg), $(round(dt; digits = 1)) s, $check; ", memory_note())
            append_result(TASK, M.name; row..., obs1 = m1, obs2 = m2, f = res.cost, iterations = res.numfg, converged, eps_last = res.normgrad, res.timed_out, time_s = dt, check, (XI ? xi_columns(res) : (;))...)
            if XI
                dir = mkpath(joinpath(outdir, "states"))
                jldsave(joinpath(dir, "$(MODEL)_$(chienv)_$(chipeps)_beta$β.jld2"); res.psi, β, chipeps, chienv, M.D_CE, pepo = pepo_name(M))
            end
        catch err
            @error "OBS $CASE β = $β failed" exception = (err, catch_backtrace())
            append_result(TASK, M.name; row..., converged = false, timed_out = false, time_s = time() - t0, check = "ERROR: " * first(sprint(showerror, err), 120))
        end
        GC.gc()
        flush(stdout); flush(stderr)
    end
    write_timer_csv(timing_file(model_data_dir(TASK, M.name), M.D_CE, pepo_name(M), CASE, chienv, chipeps; part = get(ENV, "CE_BETAS_PART", "")), timer_rows(FastBpeps.timer_dict()))
    return nothing
end

main()
