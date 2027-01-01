# BP and CTMRG3D (the projectors :svd and :oblique, and the variants of the octant) for one model of models.jl at one (χenv, χpeps), on the PEPOs of the PEPO file, with a cold start at every β.
# Every observation is one row in data/<task>/<model>/results.csv; the timings of every case go to the run folder next to it (plot_timing.jl).

using TensorKit, TensorKitTensors, MPSKit, PEPSKit, ClusterExpansions
using LinearAlgebra, Random, JLD2, TimerOutputs
const CE = ClusterExpansions
const to = CE.to

include(joinpath(@__DIR__, "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "initial_pepos", "pepos.jl"))
include(joinpath(@__DIR__, "..", "tools", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "tools", "timing_io.jl"))
include(joinpath(@__DIR__, "..", "tools", "pepo_cost.jl"))

# ======================================================================================================================
# Settings (a job passes CE_MODEL, CE_DIMS, CE_CASES, CE_BETAS, CE_RUN, CE_TASK, CE_CORES, CE_BUDGET_S, CE_MAX_OBS_FACTOR, CE_MAXITER, CE_RAM_GIB, CE_INIT, CE_INIT_SEED, CE_TRACE, CE_VERBOSITY and CE_FOLD_EXPONENTS)
# ======================================================================================================================
const MODEL = get(ENV, "CE_MODEL", "tfim_g0")
const M = model_settings(MODEL)
const chienv, chipeps = job_dims((8, 4))
const β_obs = job_betas(M, get(ENV, "CE_BETAS", "compare"))                       # compare, near, high or a list (models.jl)
const CORES = env_override("CE_CORES", s -> parse(Int, s), Threads.nthreads())    # Julia and BLAS threads
const BUDGET_S = contraction_budget_s(env_override("CE_BUDGET_S", s -> parse(Float64, s), default_budget_s(CORES)), CORES, M.name, M.D_CE, pepo_name(M), β_obs)
const MAX_OBS_FACTOR = env_override("CE_MAX_OBS_FACTOR", s -> parse(Float64, s), 2.0)   # one β gets at most this times its equal share of the budget
const MIN_SECONDS_OBS = 60.0
const MINITER = 3
const MAXITER = env_override("CE_MAXITER", s -> parse(Int, s), 0)                 # 0: MAXITERS
const MAXITERS = (; octant = 1000, others = 300)
const TOLS = (; octant = 1.0e-6, others = 1.0e-7)                                 # the octant levels off at ϵ ≈ 1e-7 - 1e-6, where m has settled
const INIT = env_override("CE_INIT", Symbol, ctmrg_init(M))                       # cold start: bp or bp_first (the cube of O tensors closed with the BP messages, see ctmrg_init in models.jl), random, ones or nishino_okunishi
const INIT_SEED = env_override("CE_INIT_SEED", s -> parse(Int, s), 1)
const TRACE = env_override("CE_TRACE", s -> parse(Int, s), 0)                     # > 0: also the observables after every TRACE iterations (a line TRACE in the log)
const VERBOSITY = env_override("CE_VERBOSITY", s -> parse(Int, s), 0)             # 1: ϵ of every iteration in the log
const RAM_GIB = env_override("CE_RAM_GIB", s -> parse(Float64, s), ON_HORTENSE ? 5.0 : 3.0)   # RAM budget of the sliced contraction: TREE_CURRENT with the fewest cuts
const ONESITE_KWARGS = (; machine = "hortense", plans = nothing)
const STAGNATION = (; stagnation_window = 20)                                     # stop without progress, for the projectors whose ϵ may stay large
const FOLD_EXPONENTS = env_override("CE_FOLD_EXPONENTS", parse_betas, [0.0, 0.15, 0.3, 0.6, 1.0])
const BP_RUN = (; init_seed = INIT_SEED, maxiter = 50_000, tol = 1.0e-12)
# The cases (the name is the column case of the results); BP is in every job, it is cheap
const CASES_ALL = [
    "svd_P05" => (; projectors = :svd, projector_exponent = 0.5),
    "svd_P0" => (; projectors = :svd, projector_exponent = 0.0, STAGNATION...),
    "svdclass_P05" => (; projectors = :svd, class_projectors = true),
    "svdclass_P0" => (; projectors = :svd, projector_exponent = 0.0, class_projectors = true, STAGNATION...),
    # P = 0 from the random start, without the stagnation stop (m settles, ϵ does not)
    "svd_P0long" => (; projectors = :svd, projector_exponent = 0.0, init = :random),
    # the fixed point of :oblique depends on west_updates (check_ctmrg3d_west_updates.jl), so we keep :auto; the others use one West update per side
    "oblique" => (; projectors = :oblique, west_updates = :auto, STAGNATION...),
    # P = 0: the corner spectrum settles after about 10 iterations, long before the observables, so ϵ alone would stop it too early
    "obliqueclass" => (; projectors = :oblique, class_projectors = true, west_updates = :auto, miniter = 100, STAGNATION...),
    "octantunweighted" => (; ctm_alg = CTMRG3DOctant, face_projector = :unweighted),
    "octantsigmaweighted" => (; ctm_alg = CTMRG3DOctant, face_projector = :sigma_weighted),
    "octantleadweighted" => (; ctm_alg = CTMRG3DOctant, face_projector = :lead_weighted),
    # the projectors from the whole cube of eight octants (ctmrg3D_full.jl): both, or only P_c
    "octantfull" => (; ctm_alg = CTMRG3DOctant, corner_projector = :full, face_projector = :full),
    "octantfullcorner" => (; ctm_alg = CTMRG3DOctant, corner_projector = :full, face_projector = :lead_weighted),
    # P_f from the fidelity of the half cube, with the exponent Ξ of the lowest free energy (fold_scan)
    "octantfold" => (; ctm_alg = CTMRG3DOctant, face_projector = :fold),
    # the octant without cube symmetry, on the real PEPO without cube symmetry of bh_a and xy_h1.5 (for the other models on their normal PEPO)
    "octantgeneral" => (; ctm_alg = CTMRG3DOctantGeneral),
]
const CASES = filter(c -> c[1] in job_cases([is_layered(M) ? "octantgeneral" : "octantleadweighted", "svd_P05"], first.(CASES_ALL)), CASES_ALL)
# ======================================================================================================================

kind(case) = startswith(case, "octant") ? :octant : :others
case_tol(case) = TOLS[kind(case)]
case_maxiter(case) = MAXITER > 0 ? MAXITER : MAXITERS[kind(case)]
ctm_kwargs(case, kw) = (; miniter = MINITER, maxiter = case_maxiter(case), tol = case_tol(case), init = INIT, init_seed = INIT_SEED, verbosity = VERBOSITY, ram_gib = RAM_GIB, onesite_kwargs = ONESITE_KWARGS, kw...)

const NAMES = model_observable_names(M)
common_columns(run, β) = (; run, pepo = pepo_name(M), M.D_CE, beta = β, obs1_name = NAMES[1], obs2_name = NAMES[2])

# the traced tensor O and the tensors with an observable, with the legs of the environment
function O_and_Ms(PEPO, obss)
    @tensor O[-1 -2 -3 -4 -5 -6] := twist(PEPO, 2)[1 1; -1 -2 -3 -4 -5 -6]
    O = flip(permute(O, ((), (1, 2, 3, 4, 5, 6))), [4 5 6])
    Ms = map(obss) do obs
        @tensor Mo[-1 -2 -3 -4 -5 -6] := twist(PEPO, 2)[1 2; -1 -2 -3 -4 -5 -6] * obs[2; 1]
        flip(permute(Mo, ((), (1, 2, 3, 4, 5, 6))), [4 5 6])
    end
    return O, Ms
end

function run_bp(Os, obss, run)
    for (β, O) in zip(β_obs, Os)
        t = @elapsed (vals, _, ϵs) = bp_expectation_value(O, obss; init = model_init(M), return_messages = true, BP_RUN...)
        converged = ϵs[end] < BP_RUN.tol
        println("OBS bp β = $β: $(NAMES[1]) = $(real(vals[1])), $(NAMES[2]) = $(real(vals[2])), $(length(ϵs)) iterations, $(converged ? "converged" : "not converged")")
        append_result(TASK, M.name; algorithm = "BP", case = "bp", common_columns(run, β)..., chi_peps = 0, chi_env = 0, obs1 = real(vals[1]), obs2 = real(vals[2]), iterations = length(ϵs), converged,
                      eps_last = ϵs[end], timed_out = false, time_s = t, cores = CORES, check = converged ? "ok" : "not converged")
    end
    return nothing
end

# One observation: the environment, then O and both observables contracted once each. Returns the columns of the row
function observe(case, kw, β, PEPO, obss, allowed)
    t0 = time()
    O, Ms = O_and_Ms(PEPO, obss)
    env, ϵs, timed_out, vals, t_ctmrg, t_contract = nothing, Float64[], false, Float64[], 0.0, 0.0
    while true
        n = case_maxiter(case) - length(ϵs)
        t_ctmrg += @elapsed (_, env, ϵnew, timed_out) = MPSKit.expectation_value(PEPO, [], ℂ^chipeps, ℂ^chienv; ctm_kwargs(case, kw)..., return_env = true, env0 = env,
                                                                                maxiter = TRACE > 0 ? min(TRACE, n) : n, max_seconds = max(1.0, allowed - (time() - t0)))
        append!(ϵs, ϵnew)
        t_contract += @elapsed CE.@timeit to "contractions of O and the observables" begin
            den = CE.contract_onesite_dispatch(env, O, RAM_GIB; ONESITE_KWARGS...)
            vals = [real(CE.contract_onesite_dispatch(env, Mo, RAM_GIB; ONESITE_KWARGS...) / den) for Mo in Ms]
        end
        (ϵs[end] < case_tol(case) || timed_out || TRACE == 0 || length(ϵs) >= case_maxiter(case)) && break
        println("TRACE $case β = $β: $(length(ϵs)) iterations, ϵ = $(ϵs[end]), $(NAMES[1]) = $(vals[1]), $(NAMES[2]) = $(vals[2])")
        flush(stdout)
    end
    converged = ϵs[end] < case_tol(case)
    check = converged ? "ok" : timed_out ? "timed out" : length(ϵs) < case_maxiter(case) ? "stopped (no progress)" : "not converged"
    return (; obs1 = vals[1], obs2 = vals[2], iterations = length(ϵs), converged, eps_last = ϵs[end], timed_out, time_ctmrg_s = t_ctmrg, time_contract_s = t_contract, check)
end

# octantfold: every Ξ gives a line FOLD in the log, the row is the one with the lowest f. octantfull: the full-cube projectors at the same measure.
# f and the observables come from the boundary PEPS; for octantfull the observables from the contraction of the 27 tensors are in the column check (env ...), because there these projectors end at the BP value.
function observe_boundary(case, kw, β, PEPO, obss, allowed)
    kwargs = (; miniter = MINITER, maxiter = case_maxiter(case), tol = case_tol(case), init = INIT, init_seed = INIT_SEED, max_seconds = allowed)
    if case == "octantfull"
        env_vals, env, ϵs, timed_out = MPSKit.expectation_value(PEPO, obss, ℂ^chipeps, ℂ^chienv; kw..., return_env = true, kwargs...)
        f, vals = CE.boundary_free_energy(PEPO, env, obss)
        r = (; f, vals, iters = length(ϵs), eps = ϵs[end], timed_out)
        note = "env " * join([round(real(v); digits = 6) for v in env_vals], " ")
    else
        rs = fold_scan(PEPO, obss, ℂ^chipeps, ℂ^chienv; exponents = FOLD_EXPONENTS, kwargs...)
        label(r) = "Xi $(isnan(r.Ξ) ? "lead" : round(r.Ξ; digits = 4))"
        foreach(r -> println("FOLD β = $β: $(label(r)), f = $(r.f), $(NAMES[1]) = $(r.vals[1]), $(NAMES[2]) = $(r.vals[2]), $(r.iters) iterations, ϵ = $(r.eps)"), rs)
        r, note = rs[1], label(rs[1])
    end
    converged = r.eps < case_tol(case)
    return (; obs1 = real(r.vals[1]), obs2 = real(r.vals[2]), r.f, iterations = r.iters, converged, eps_last = r.eps, r.timed_out, check = (converged ? "ok" : r.timed_out ? "timed out" : "not converged") * "; " * note)
end

function run_case(case, kw, Os, obss, outdir)
    @info "===== $MODEL, case $case, (χenv, χpeps, D_CE) = ($chienv, $chipeps, $(M.D_CE)), budget $BUDGET_S s ====="
    reset_timer!(to)
    CE.reset_max_alloc!()
    t_case = time()
    for (i, β) in enumerate(β_obs)
        allowed = obs_seconds_allowed(BUDGET_S, t_case, length(β_obs) - i + 1; min_s = MIN_SECONDS_OBS, max_s = MAX_OBS_FACTOR * BUDGET_S / length(β_obs))
        row = (; algorithm = "CTMRG3D", case, common_columns(basename(outdir), β)..., chi_peps = chipeps, chi_env = chienv, allowed_s = allowed, budget_s = BUDGET_S, cores = CORES)
        t0 = time()
        try
            r = CE.@timeit to "observations" (case in ("octantfold", "octantfull") ? observe_boundary : observe)(case, kw, β, Os[i], obss, allowed)
            dt = time() - t0
            r = (; r..., check = r.check * (M.exact ? check_m(β, r.obs1) : ""))
            println("OBS $case β = $β: $(NAMES[1]) = $(r.obs1), $(NAMES[2]) = $(r.obs2), $(r.iterations) iterations, ϵ = $(r.eps_last), $(round(dt; digits = 1)) s, $(r.check); ", memory_note())
            append_result(TASK, M.name; row..., r..., time_s = dt)
        catch err
            @error "OBS $case β = $β failed" exception = (err, catch_backtrace())
            append_result(TASK, M.name; row..., converged = false, timed_out = false, time_s = time() - t0, check = "ERROR: " * first(sprint(showerror, err), 120))
        end
        GC.gc()
        flush(stdout); flush(stderr)
    end
    write_timer_csv(joinpath(outdir, "timing_$(case)_$(chienv)_$(chipeps)_D$(M.D_CE).csv"), timer_rows(to))
    return nothing
end

function main()
    BLAS.set_num_threads(CORES)
    outdir = run_dir(TASK, M.name)
    open(io -> println(io, "CTMRG3D $MODEL ($M), PEPO $(pepo_name(M)), (χenv, χpeps, D_CE) = ($chienv, $chipeps, $(M.D_CE)), β = $β_obs, cases = $(first.(CASES)), budget $BUDGET_S s on $CORES cores, MAXITER = $MAXITER, ",
                       "MAXITERS = $MAXITERS, TOLS = $TOLS, INIT = $INIT, INIT_SEED = $INIT_SEED, TRACE = $TRACE, RAM_GIB = $RAM_GIB, Julia $VERSION, host $(gethostname())"), joinpath(outdir, "settings.txt"), "a")
    obss = model_observables(M)
    Os = load_pepos(MODEL, β_obs; version = :cube)
    @info "$MODEL: PEPO $(pepo_name(M)), D_CE $(M.D_CE), run folder $outdir"
    # compilation at tiny dimensions, not measured
    for (case, kw) in CASES
        _, env, = MPSKit.expectation_value(Os[1], [], ℂ^2, ℂ^4; ctm_kwargs(case, kw)..., return_env = true, miniter = 0, maxiter = 1)
        O, Ms = O_and_Ms(Os[1], obss)
        foreach(X -> CE.contract_onesite_dispatch(env, X, RAM_GIB; ONESITE_KWARGS...), (O, Ms...))
    end
    run_bp(Os, obss, basename(outdir))
    for (case, kw) in CASES
        nosym = case == "octantgeneral" && has_complex_pepo(M)
        run_case(case, kw, nosym ? load_pepos(MODEL, β_obs; version = :nosym) : Os, obss, outdir)
    end
    return nothing
end

main()
