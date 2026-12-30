# The vbPEPS run on the tensors of the PEPO file, shared by run_vbpeps.jl and the checks of the vbPEPS: the settings of the optimization, one start of one observation, and the start rules.
# It works with BetterPEPSKit (environment development/fast_vbpeps, module FastBpeps); vbpeps_observe_pepskit is the same observation with PEPSKit (the clone), only for check_vbpeps_implementations.jl.

# boundary CTMRG: C4v symmetric (every PEPO has the symmetry of the square layer), block-Krylov decompositions (sparse) and the gap cut (truncation_*); its error often stays at 1e-8 - 1e-6 (gap cut),
# a lower tolerance only runs to boundary_maxiter. The gradient keeps the environments fixed (differentiate_environment = false).
const VBPEPS_KWARGS = (;
    boundary_c4v = true, symmetric = true, sparse = true, truncation_window = 4, truncation_rtol = 1.0e-3,
    boundary_tol = env_override("CE_BOUNDARY_TOL", s -> parse(Float64, s), 1.0e-6), boundary_tol_fresh = 1.0e-8,          # in the optimization, and for the guard and the result
    boundary_maxiter = env_override("CE_BOUNDARY_MAXITER", s -> parse(Int, s), 100),
    boundary_verbosity = env_override("CE_BOUNDARY_VERBOSITY", s -> parse(Int, s), 1),   # 3: the error of every boundary CTMRG iteration
    gradient_tol = env_override("CE_GRADIENT_TOL", s -> parse(Float64, s), 1.0e-6), gradient_maxiter = 20, gradient_krylovdim = 30,
    optimizer_memory = 64, optimizer_tol = env_override("CE_OPTIMIZER_TOL", s -> parse(Float64, s), 1.0e-6),
    optimizer_maxiter = env_override("CE_MAXITER", s -> parse(Int, s), 1000), optimizer_verbosity = 2, differentiate_environment = false,
    precondition = env_override("CE_PRECONDITION", s -> parse(Bool, s), true), regularization = 100.0, regularization_min = 1.0e-4,
    # stop when f went down by less than stall_tol in stall_iterations iterations or stall_calls calls
    stall_iterations = 5, stall_calls = 30, stall_tol = env_override("CE_STALL_TOL", s -> parse(Float64, s), 1.0e-8),
)
const STALL_GRADIENT = 5.0e-4            # a run that stopped because f no longer went down counts as converged if its gradient norm is below this
const GUARD_EVERY = env_override("CE_GUARD_EVERY", s -> parse(Int, s), 25)   # with the guard: a fresh check of the cost every GUARD_EVERY iterations

# One start of one observation with BetterPEPSKit. input: a row of load_bpeps_tensors; start = :bp, a number of power steps (START_STEPS of pepos.jl) or :warm (from the kept state of case name).
# Every start keeps its own state (name#start). Returns (result, key of the state); the result has cost, numfg, timed_out, normgrad, m = [m1, m2], f_fresh, ...
function vbpeps_observe(name, input, chipeps, chienv, start, allowed; guard = false, fresh_check = true, spectra = false, kwargs...)
    key = "$name#$(start_name(start))"
    psi0 = start === :warm ? nothing : start_state(input, start, chipeps)
    res = FastBpeps.run_observation(key, input.O, input.M, psi0, chipeps, chienv; warm = start === :warm, warm_from = name, seed = rand(1:typemax(Int32)), fresh_check, spectra,
                                    max_seconds = Float64(allowed), guard_every = guard ? GUARD_EVERY : 0, VBPEPS_KWARGS..., kwargs...)
    return res, key
end

# Compilation, not measured: a cold and a warm call with tiny settings
function vbpeps_warmup(input, chipeps, chienv; start = :bp)
    tiny = (; optimizer_maxiter = 1, boundary_maxiter = 100)
    _, key = vbpeps_observe("warmup", input, chipeps, chienv, start, Inf; tiny...)
    FastBpeps.copy_state!("warmup", key)
    vbpeps_observe("warmup", input, chipeps, chienv, :warm, Inf; tiny...)
    return nothing
end

# The same observation with PEPSKit (ClusterExpansions.bpeps_optimize), from a random start state after `start` power steps with the seed of the PEPO file. PEPO: the 3D PEPO
function vbpeps_observe_pepskit(PEPO, obss, chipeps, chienv, start, seed, allowed)
    Random.seed!(seed)
    kw = (; boundary_alg_type = C4vCTMRG, symmetrization = RotateReflect(), VBPEPS_KWARGS.boundary_tol, VBPEPS_KWARGS.boundary_maxiter, VBPEPS_KWARGS.boundary_verbosity, VBPEPS_KWARGS.gradient_tol,
          gradient_maxiter = 5, gradient_krylovdim = 20, VBPEPS_KWARGS.optimizer_memory, VBPEPS_KWARGS.optimizer_tol, VBPEPS_KWARGS.optimizer_maxiter, VBPEPS_KWARGS.optimizer_verbosity,
          differentiate_environment = false)
    r = ClusterExpansions.bpeps_optimize(PEPO, ℂ^chipeps, ℂ^chienv; state0 = nothing, maxiter_init = start, max_seconds = allowed, kw...)
    m = ComplexF64.(ClusterExpansions.bpeps_observables(PEPO, obss, r))
    f_fresh = ClusterExpansions.bpeps_fresh_cost(PEPO, r.psi, ℂ^chienv; kw...)
    return (; r.cost, r.numfg, r.timed_out, normgrad = r.normgradhistory === nothing ? NaN : last(r.normgradhistory), m, f_fresh)
end

# The text of the column check
function vbpeps_check_text(res, note)
    stalled = get(res, :stalled, false) && res.normgrad > VBPEPS_KWARGS.optimizer_tol
    conv = !res.timed_out && res.normgrad <= (stalled ? STALL_GRADIENT : VBPEPS_KWARGS.optimizer_tol)
    stalled && (note *= "; f no longer decreases")
    rounds = (get(res, :round, 1) > 1 ? "; round $(res.round)" : "") * (get(res, :jumps, 0) > 0 ? "; $(res.jumps) jumps of f" : "")
    guard = get(res, :guard_checks, 0) > 0 ? "; guard: $(res.guard_checks) checks" * (res.guard_stopped ? ", stopped" : "") : ""
    return conv, (conv ? "ok" : res.timed_out ? "timed out" : "not converged") * "; " * note * rounds * guard
end

# ======================================================================================================================
# The start rules
# ======================================================================================================================
# Start rule of the vbPEPS (check_vbpeps_starts.jl). After every optimization we recompute f with fresh environments (f_fresh); if it differs
# more than VBPEPS_CHECK_TOL from the f of the run, the run sat on a wrong environment and we start again with the next start. 
# The current order (found emperically): 
#    If far away from β_c: first try k0, if k0 failed try k1.
#    If close to β_c (within VBPEPS_K1_WINDOW of βc): first try k1, if k1 failed try k0
# If warm start is enabled (not default): then same as above but first run/test warm, if that fails go to k0/k1 checks
# We keep the first run that passes the check; if none passes, the run with the
# smallest difference (the f_fresh of a failed run is not reliable either). The first start gets at most VBPEPS_FIRST_FRACTION of the time, so that
# a retry always keeps the rest; a retry needs at least VBPEPS_RETRY_MIN_S seconds left.
const VBPEPS_CHECK_TOL = env_override("CE_CHECK_TOL", s -> parse(Float64, s), 1.0e-5)
const VBPEPS_K1_WINDOW = 0.006
const VBPEPS_FIRST_FRACTION = 2 / 3
const VBPEPS_RETRY_MIN_S = 120.0

start_name(s) = s === :warm ? "warm" : s === :bp ? "bp" : "k$s"

# run_start(s, seconds) runs one start s (:warm, 0 or 1 power steps) with at most `seconds` and returns (; res, state); res has cost, numfg,
# timed_out, normgrad, m and f_fresh. Returns (; kept = the kept run, runs = all runs, note = a text for the check column).
function vbpeps_starts(run_start, β, βc, allowed; warm::Bool = false)
    # True if nearby beta_c
    near = !warm && βc !== nothing && abs(β - βc) <= VBPEPS_K1_WINDOW + 1.0e-12
    # List of starts to try in what order for each β
    todo = Any[(warm ? [:warm, 0, 1] : near ? [1, 0] : [0, 1])...]
    runs = []
    t0 = time()
    while !isempty(todo)
        # Next start to try:
        s = popfirst!(todo)
        # Allowed time left
        left = allowed - (time() - t0)
        # First starts always starts, next start only if enough time left
        isempty(runs) || left >= VBPEPS_RETRY_MIN_S || break
        # Run the vbpeps with given start and given time budget
        r = run_start(s, isempty(runs) ? VBPEPS_FIRST_FRACTION * allowed : left)
        # A run that the guard stopped before any check passed returns its start state: we count it as failed
        stuck = get(r.res, :guard_stopped, false) && get(r.res, :guard_good_iter, -1) == 0
        # Check the fresh f with obtained f (also for unguarded vbPEPS runs)
        ok = !stuck && isfinite(r.res.f_fresh) && abs(r.res.f_fresh - r.res.cost) <= VBPEPS_CHECK_TOL
        push!(runs, (; start = s, r.res, r.state, ok, stuck))
        # Stop at first good run
        ok && break
    end

    # Choose the best fitting result
    Δf(r) = !r.stuck && isfinite(r.res.f_fresh) ? abs(r.res.f_fresh - r.res.cost) : Inf
    good = filter(r -> r.ok, runs)
    kept = isempty(good) ? runs[argmin(map(Δf, runs))] : only(good)
    Δfs(r) = string(round(Δf(r); sigdigits = 2))
    run_note(r) = r.stuck ? "guard stop at the start" : "f_fresh $(round(r.res.f_fresh; sigdigits = 8)) Δf $(Δfs(r))"
    note = "start $(start_name(kept.start))" * (length(runs) == 1 ? (kept.stuck ? " (guard stop at the start)" : " (Δf $(Δfs(kept)))") :
           " of " * join(["$(start_name(r.start)): $(run_note(r))" for r in runs], " / ")) *
           (isempty(good) ? "; fresh-f check failed" : "")
    return (; kept, runs, note)
end

# The start of the old vbPEPS method (case k20): one cold start after K20_STEPS power steps with all the time, no fresh check and no retry.
# Returns the same as vbpeps_starts.
const K20_STEPS = 20
function vbpeps_k20_start(run_start, allowed)
    r = run_start(K20_STEPS, allowed)
    kept = (; start = K20_STEPS, r.res, r.state, ok = true, stuck = false)
    return (; kept, runs = [kept], note = "start k$K20_STEPS (no fresh check)")
end

# The BP start, the start of run_vbpeps.jl: one cold start from the BP start state (bp_start_state in pepos.jl) with all the
# time and the fresh-f check, no retry. Returns the same as vbpeps_starts.
function vbpeps_bp_start(run_start, allowed)
    r = run_start(:bp, allowed)
    stuck = get(r.res, :guard_stopped, false) && get(r.res, :guard_good_iter, -1) == 0
    Δf = abs(r.res.f_fresh - r.res.cost)
    ok = !stuck && isfinite(r.res.f_fresh) && Δf <= VBPEPS_CHECK_TOL
    kept = (; start = :bp, r.res, r.state, ok, stuck)
    note = "start bp" * (stuck ? " (guard stop at the start)" : " (Δf $(round(Δf; sigdigits = 2)))") * (ok ? "" : "; fresh-f check failed")
    return (; kept, runs = [kept], note)
end
