# The vbPEPS run on the tensors of the PEPO file, shared by run_vbpeps.jl and the checks of the vbPEPS: the settings of the optimization, one start of one observation, and the start.
# It works with BetterPEPSKit (environment development/fast_vbpeps, module FastBpeps).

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
# The start
# ======================================================================================================================
# After the optimization we recompute f with fresh environments (f_fresh); if it differs more than VBPEPS_CHECK_TOL from the f of the run, the run sat on a wrong environment.
const VBPEPS_CHECK_TOL = env_override("CE_CHECK_TOL", s -> parse(Float64, s), 1.0e-5)
start_name(s) = s === :warm ? "warm" : s === :bp ? "bp" : "k$s"

# The BP start, the start of run_vbpeps.jl: run_start(s, seconds) runs the start s with at most `seconds` and returns (; res, state); one cold start from the BP start state (bp_start_state in pepos.jl) with all the
# time and the fresh-f check, no retry. Returns (; kept = the run, runs, note = a text for the check column).
function vbpeps_bp_start(run_start, allowed)
    r = run_start(:bp, allowed)
    stuck = get(r.res, :guard_stopped, false) && get(r.res, :guard_good_iter, -1) == 0
    Δf = abs(r.res.f_fresh - r.res.cost)
    ok = !stuck && isfinite(r.res.f_fresh) && Δf <= VBPEPS_CHECK_TOL
    kept = (; start = :bp, r.res, r.state, ok, stuck)
    note = "start bp" * (stuck ? " (guard stop at the start)" : " (Δf $(round(Δf; sigdigits = 2)))") * (ok ? "" : "; fresh-f check failed")
    return (; kept, runs = [kept], note)
end
