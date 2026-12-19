# Helpers for the compare scripts (comparing/) and for the vbPEPS profiling script: sanity checks of f and m, the parts of a profile that the job scripts choose, the warm-start rule, 
# the time limit of an observation, the results file of all Ising compare runs and the spread plot.
# The functions get their settings as arguments; the including script needs using TensorKit, TensorKitTensors, MPSKit, PEPSKit, ClusterExpansions, Plots, LinearAlgebra.

# Log lines that reach the job log at once: Julia buffers stderr and stdout when they are a file, so the log of a job that is killed would be lost.
# This logger passes every message on to the logger we had and then flushes both streams (installed when this file is included).
import Logging
import FileWatching
struct FlushingLogger <: Logging.AbstractLogger
    inner::Logging.AbstractLogger
end
Logging.min_enabled_level(l::FlushingLogger) = Logging.min_enabled_level(l.inner)
Logging.shouldlog(l::FlushingLogger, args...) = Logging.shouldlog(l.inner, args...)
Logging.catch_exceptions(l::FlushingLogger) = Logging.catch_exceptions(l.inner)
function Logging.handle_message(l::FlushingLogger, args...; kwargs...)
    Logging.handle_message(l.inner, args...; kwargs...)
    flush(stdout)
    flush(stderr)
    return nothing
end
Logging.global_logger() isa FlushingLogger || Logging.global_logger(FlushingLogger(Logging.global_logger()))

include(joinpath(@__DIR__, "save_figure.jl"))   # save_figure and panel_figure

# A figure of the compare scripts: the panels next to each other (a panel that is nothing is left out), 800 px wide per panel (at least 1100 px), with the title above it.
# The title may have two lines ("\n"); plot_titlevspan gives them room, so that they do not run into the titles of the panels. The thesis version saves every panel on its own.
function compare_figure(panels, title; height = 560, titlefontsize = 11)
    ps = filter(!isnothing, panels)
    return panel_figure(ps; layout = (1, length(ps)), size = (max(800 * length(ps), 1100), height), margin = 6Plots.mm, bottom_margin = 8Plots.mm, left_margin = 8Plots.mm,
                        plot_title = title, plot_titlefontsize = titlefontsize, plot_titlevspan = (count(==('\n'), title) + 1) * 2.2 * titlefontsize / height)
end

# Memory of this Julia process: on Hortense Julia sees the whole node, so its garbage collector lets garbage grow far past the job limit.
# The job scripts therefore pass --heap-size-hint, the compare scripts call GC.gc() after every observation, and we log the memory (memory_info once, memory_note per observation).
gib_str(x) = string(round(x / 2^30; digits = 2))
memory_note() = "peak RSS $(gib_str(Sys.maxrss())) GiB, live $(gib_str(Base.gc_live_bytes())) GiB"
function memory_info()
    hint = try Int(Base.JLOptions().heap_size_hint) catch; 0 end
    return "Julia memory: Sys.total_memory = $(gib_str(Sys.total_memory())) GiB, heap-size hint = " * (hint > 0 ? "$(gib_str(hint)) GiB" : "none")
end

# A per-job setting of the compare scripts: the value of the environment variable name, read with parse_one, or default if it is not set
env_override(name, parse_one, default) = haskey(ENV, name) ? parse_one(ENV[name]) : default
# A β list of such a setting: separated by _ (qsub -v splits at commas), also , ; or spaces; sorted
parse_betas(s) = sort(parse.(Float64, split(s, r"[_,; ]+"; keepempty = false)))

# Warm start rule of the :warm cases (both compare scripts): warm from the previous β, except for a β closer than `window` to βc (`βc = nothing`:
# always warm). Near βc a warm start stays in the (symmetric) state of the previous β, so there we start cold.
warm_start_at(β, βc, window) = βc === nothing || abs(β - βc) >= window

# Start rule of the vbPEPS (both vbPEPS compare scripts). After every optimization we recompute f with fresh environments (f_fresh); if it differs
# more than VBPEPS_CHECK_TOL from the f of the run, the run sat on a wrong environment and we start again with the next start. 
# The current order (found emperically): 
#    If far away from β_c: first try k0, if k0 failed try k1.
#    If close to β_c (within VBPEPS_K1_WINDOW of βc): first try k1, if k1 failed try k0
# If warm start is enabled (not default): then same as above but first run/test warm, if that fails go to k0/k1 checks
# We keep the first run that passes the check; if none passes, the run with the
# smallest difference (the f_fresh of a failed run is not reliable either). The first start gets at most VBPEPS_FIRST_FRACTION of the time, so that
# a retry always keeps the rest; a retry needs at least VBPEPS_RETRY_MIN_S seconds left.
const VBPEPS_CHECK_TOL = env_override("CE_COMPARE_CHECK_TOL", s -> parse(Float64, s), 1.0e-5)
const VBPEPS_K1_WINDOW = env_override("CE_COMPARE_K1_WINDOW", s -> parse(Float64, s), 0.006)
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

# The start of the old vbPEPS method (cases ending in _k20): one cold start after K20_STEPS power steps with all the time, no fresh check and no retry.
# Returns the same as vbpeps_starts.
const K20_STEPS = 20
k20_case(name) = endswith(name, "_k20")
function vbpeps_k20_start(run_start, allowed)
    r = run_start(K20_STEPS, allowed)
    kept = (; start = K20_STEPS, r.res, r.state, ok = true, stuck = false)
    return (; kept, runs = [kept], note = "start k$K20_STEPS (no fresh check)")
end

# The BP start (cases ending in _bp, the default vbPEPS method): one cold start from the BP start state (bp_start_state in pepo_files.jl) with all the
# time and the fresh-f check, no retry. Returns the same as vbpeps_starts.
bp_case(name) = endswith(name, "_bp")
function vbpeps_bp_start(run_start, allowed)
    r = run_start(:bp, allowed)
    stuck = get(r.res, :guard_stopped, false) && get(r.res, :guard_good_iter, -1) == 0
    Δf = abs(r.res.f_fresh - r.res.cost)
    ok = !stuck && isfinite(r.res.f_fresh) && Δf <= VBPEPS_CHECK_TOL
    kept = (; start = :bp, r.res, r.state, ok, stuck)
    note = "start bp" * (stuck ? " (guard stop at the start)" : " (Δf $(round(Δf; sigdigits = 2)))") * (ok ? "" : "; fresh-f check failed")
    return (; kept, runs = [kept], note)
end

# ======================================================================================================================
# Sanity check of the final cost f = −ln λ = −(1/N) ln Z:
# Where: 
# - f = β F / N = free energy per site multiplied by β (F = E − T·S -> f = β e − s) (Low T, E wins: f → −3β) (high T, S wins, f → −ln 2)
# - Z = Σ_σ exp(β Σ_bonds σᵢσⱼ), 
# - λ = λ3/λ2 =  <psi| O |psi> / <psi|psi>, λ3 and λ2 are PER-site values, so also λ = Z^{1/N} = Λ^{1/(Lx Ly)}.)
# - Λ is the largest eigenvalue of T (transfer operator in z plane): Z = Tr(T^Lz) ≈ Λ^Lz
# - N = Lx·Ly·Lz sites and 3N bounds
# - H = −Σ_bonds σᵢσⱼ
# classical 3D Ising (J = 1, g = 0)
#
# Rigorous bounds for the exact f:  -(log 2 + 3β) <= f <= -3β  (all-up product state gives -3β, so an optimized f above -3β means the optimization failed).
# lower bound (saturated af β=0): Every bond factor is at most e^β (if both bonds alligned), 2^N configurations in total, 3N bonds
#             Therefore Z<=2^N e^{3Nβ}, with corresponding f ≥ −(ln 2 + 3β)
# Upper bound (saturated af β=+∞): all Boltzmann weigths are positive, so Z is at least the weigth of any single configurations
#              Z is summ over all configurations, we then take the largest single term in the sum, which corresponds to one where all spins are UP (or DOWN)), then we get
#              contribution of e^{3Nβ}, therefore Z ≥ e^{3Nβ}, this corresponds f ≤ −3β (in case of current ferromagnet model we indeed expect the all UP and all DOWN terms in Z to hold most weigth by far)
# 
# High temperature series: f < -(ln 2 + 3 ln cosh β + 3 (tanh β)⁴)
#       This can be derived as follows:  e^{βσσ} = cosh β (1 + tanh β · σσ)
#       Z = Σ_σ exp(β Σ_bonds σᵢσⱼ) = 2^N (cosh β)^{3N} Σ_{closed loops} (tanh β)^{loop length}. Only loops survive: then the σ's pair up into σ² = 1 
#       ln Z / N = ln 2 + 3 ln cosh β + 3 t⁴ + (higher orders in t), with t = tanh β.
# Below βc the high-temperature series is a reference; the margin 0.01 is our choice.
# ======================================================================================================================

const βc_ising = 0.2216546265 # 3D Ising, simple cubic: βc = 0.221654626(5), Ferrenberg, Xu & Landau, Phys. Rev. E 98, 043301 (2018)

# This function performs a small check to see wether or not the converged f's are physical. Returns "ok" or "CHECK: ...".
# reference = true: also writes the high-temperature series value into the text (below βc).
function check_cost(β, f; reference = false)
    isfinite(f) || return "no result"
    msgs = String[]
    ref = ""
    f > -3β + 1.0e-6 && push!(msgs, "f above -3β: worse than the all-up product state")
    f < -(log(2) + 3β) - 1.0e-6 && push!(msgs, "f below the exact lower bound: unphysical")
    if β < βc_ising
        fref = -(log(2) + 3 * log(cosh(β)) + 3 * tanh(β)^4)
        reference && (ref = " (series $(round(fref; digits = 5)))")
        f < fref - 0.01 && push!(msgs, "f more than 0.01 below the high-temperature series: unphysical")
    end
    return (isempty(msgs) ? "ok" : "CHECK: " * join(msgs, " / ")) * ref
end

# Check of m: below βc the exact m is 0, so a clearly nonzero m there means that the symmetry was broken by the finite bond dimensions or by a failed optimization.
# Returns "" or "; CHECK: ..." (appended to the check text). window and tol are our choice.
const M_CHECK_WINDOW = 0.01      # only β ≤ βc − M_CHECK_WINDOW (near βc a small m of a finite system is expected)
const M_CHECK_TOL = 0.05         # |m| above this counts as clearly nonzero
function check_m(β, m; βc = βc_ising, window = M_CHECK_WINDOW, tol = M_CHECK_TOL)
    (β <= βc - window && abs(m) > tol) || return ""
    return "; CHECK: |m| = $(round(abs(m); sigdigits = 3)) below βc (exact 0): symmetry broken by the finite bond dimensions or the optimization"
end

# ======================================================================================================================
# Parts of a profile chosen by the Hortense job scripts (development/hpc/), with environment variables; on the laptop none is set
# ======================================================================================================================
#   CE_COMPARE_DIMS  = "chienv_chipeps_DCE" (for example "16_6_3"): these bond dimensions instead of the dims of the profile (pilot: one job per candidate)
#   CE_COMPARE_CASES = case names separated by "+" (for example "svd_cold"): only these cases (full run: one job per case, the jobs run in parallel)
#   CE_COMPARE_RUN   = name of the run and of its run folder: the parallel jobs of one run write into the same run (otherwise a new folder <date>_<time>)
# ("_" and "+" instead of commas, because qsub -v separates its variables with commas)
function compare_dims(default)
    haskey(ENV, "CE_COMPARE_DIMS") || return default
    d = Tuple(parse.(Int, split(ENV["CE_COMPARE_DIMS"], '_')))
    length(d) == 3 || error("CE_COMPARE_DIMS = $(ENV["CE_COMPARE_DIMS"]): expected chienv_chipeps_DCE, for example 16_6_3")
    return d
end
function compare_cases(default, all_cases)
    haskey(ENV, "CE_COMPARE_CASES") || return default
    cases = String.(split(ENV["CE_COMPARE_CASES"], '+'))
    all(in(all_cases), cases) || error("CE_COMPARE_CASES = $(ENV["CE_COMPARE_CASES"]): the cases are $all_cases")
    return cases
end
compare_run_dir(script_file) = haskey(ENV, "CE_COMPARE_RUN") ? mkpath(joinpath(script_data_dir(script_file), ENV["CE_COMPARE_RUN"])) : new_run_dir(script_file)

# ======================================================================================================================
# Time limit of one observation
# ======================================================================================================================
# The time (s) that observation i of a case may use: twice the fair share of what is left of the case budget,
# kept between min_s and max_s. budget_s = Inf (no case budget) gives max_s.
# budget_s = time budget of the whole case, t_case = time() at the start of the case, n_left = observations left (this one included)
# Both compare scripts use this rule, so that vbPEPS and CTMRG3D can be compared at the same budget.
obs_seconds_allowed(budget_s, t_case, n_left; min_s, max_s) = clamp(2 * (budget_s - (time() - t_case)) / n_left, min_s, max_s)


# ======================================================================================================================
# The results file of all Ising compare runs (vbPEPS and CTMRG3D)
# ======================================================================================================================
# One file for all runs of both compare scripts: data/profiling/comparing/ising_model_3D_CE_results.csv. One row per (algorithm, run, case, β).
# algorithm ("vbPEPS" or "CTMRG3D"), run (name of the run folder) and case identify a row; setting = "fixed_env" / "diff_env" (vbPEPS) or "svd" / "oblique" (CTMRG3D)
# warm_start, beta, D_CE, chi_peps, chi_env, dbeta: the settings of the observation; m_re, m_im: ⟨σᶻ⟩; f: final cost (vbPEPS)
# iterations: cost-function calls (vbPEPS) or CTMRG3D iterations; converged, eps_last: last ϵ < tol and last ϵ (CTMRG3D); timed_out, allowed_s, budget_s: the time limit of the observation and the budget of the case
# time_s: whole observation; time_ctmrg_s, time_contract_s: leading_boundary and the two contract_onesite calls (CTMRG3D); blas_threads; check: "ok", or what is wrong
# Empty fields are read as NaN (numbers) or missing (converged).
const ISING_RESULTS_PATH = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "profiling", "comparing", "ising_model_3D_CE_results.csv"))
const ISING_CSV_HEADER = "algorithm,run,case,setting,warm_start,beta,D_CE,chi_peps,chi_env,dbeta,m_re,m_im,f,iterations,converged,eps_last,timed_out," *
"allowed_s,budget_s,time_s,time_ctmrg_s,time_contract_s,blas_threads,check"



# Jobs that run at the same time append to the same results file: every append goes through a lock file next to it (path.lock), so rows cannot get
# mixed; the holder refreshes the lock every 30 s, a lock that is not refreshed for 5 minutes (5x stale_age seconds) (a job that died while writing) is taken over
# poll_interval = 0.2 s means that each jobs checks again after 0.2 s to see if file is unlocked yet
with_results_lock(f, path) = FileWatching.Pidfile.mkpidlock(f, path * ".lock"; stale_age = 60, poll_interval = 0.2)

# The results file: created with the header if it is not there (or empty); an error if it has another header.
# Several jobs can append to it at the same time: we never overwrite it, and a second header line that two jobs starting together might write is skipped by read_ising_results.
function ising_results_file(path = ISING_RESULTS_PATH)
    mkpath(dirname(path))
    with_results_lock(path) do
        (isfile(path) && filesize(path) > 0) || open(io -> println(io, ISING_CSV_HEADER), path, "a")
    end
    h = readline(path)
    h == ISING_CSV_HEADER || error("$path has another header than ISING_CSV_HEADER: rename or delete it.\n file: $h\n expected: $ISING_CSV_HEADER")
    return path
end


# Appends one row; the file is closed after every row, so the data is on disk. Fields that do not apply to the algorithm keep their default (written empty).
function append_ising_row(path; algorithm, run, case, setting, warm, β, D_CE, chipeps, chienv, dβ, m, f = NaN, iters = 0, 
                          converged = missing, eps = NaN, timed_out = false, allowed_s = Inf, budget_s = Inf, time_s, t_ctmrg = NaN, 
                          t_contract = NaN, blas = LinearAlgebra.BLAS.get_num_threads(), check)
    fld(x) = x === missing ? "" : (x isa AbstractFloat && isnan(x)) ? "" : x isa AbstractFloat ? string(round(x; sigdigits = 12)) : string(x)
    vals = (algorithm, run, case, setting, warm, β, D_CE, chipeps, chienv, dβ, real(m), imag(m), f, iters, converged, eps, timed_out,
            allowed_s, budget_s, time_s, t_ctmrg, t_contract, blas, replace(check, ',' => ' ', '\n' => ' ', '\r' => ' '))
    with_results_lock(path) do
        open(io -> println(io, join(map(fld, vals), ",")), path, "a")
    end
    return nothing
end

# The results file of the model comparison (models_3D_CE_bp_compare.jl and models_3D_CE_vbpeps_compare.jl): one row per (model, algorithm, run, case, β),
# with the two observables of the model (obs1, obs2; model_observable_names in model_pepos.jl)
const MODELS_RESULTS_PATH = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "profiling", "comparing", "models_3D_CE_results.csv"))
const MODELS_CSV_HEADER = "model,algorithm,run,case,beta,D_CE,chi_peps,chi_env,obs1_name,obs1,obs2_name,obs2,iterations,converged,eps_last,timed_out,time_s,cores,check"
function append_models_row(vals)
    mkpath(dirname(MODELS_RESULTS_PATH))
    fld(x) = x isa AbstractFloat ? (isnan(x) ? "" : string(round(x; sigdigits = 12))) : replace(string(x), ',' => ' ')
    with_results_lock(MODELS_RESULTS_PATH) do
        (isfile(MODELS_RESULTS_PATH) && filesize(MODELS_RESULTS_PATH) > 0) || open(io -> println(io, MODELS_CSV_HEADER), MODELS_RESULTS_PATH, "a")
        open(io -> println(io, join(map(fld, vals), ",")), MODELS_RESULTS_PATH, "a")
    end
    return nothing
end

# All rows of the file, optionally only those of one algorithm and/or one run
function read_ising_results(path = ISING_RESULTS_PATH; algorithm = nothing, run = nothing)
    num(s) = isempty(s) ? NaN : parse(Float64, s)
    # Turn text of CSV into Bool, if not "true" or "false" return missing
    bool(s) = s == "true" ? true : s == "false" ? false : missing
    rows = NamedTuple[]
    
    # If the file doesn't exist, return empty rows
    isfile(path) || return rows

    for line in Iterators.drop(eachline(path), 1)
        (isempty(strip(line)) || line == ISING_CSV_HEADER) && continue
        p = split(line, ','; limit = 24)
        r = (; algorithm = String(p[1]), run = String(p[2]), case = String(p[3]), setting = String(p[4]), warm = p[5] == "true", β = parse(Float64, p[6]),
            D_CE = parse(Int, p[7]), chipeps = parse(Int, p[8]), chienv = parse(Int, p[9]), dβ = num(p[10]), m_re = num(p[11]), m_im = num(p[12]),
            f = num(p[13]), iters = isempty(p[14]) ? 0 : parse(Int, p[14]), converged = bool(p[15]), eps = num(p[16]), timed_out = p[17] == "true",
            allowed_s = num(p[18]), budget_s = num(p[19]), time_s = num(p[20]), t_ctmrg = num(p[21]), t_contract = num(p[22]),
            blas = isempty(p[23]) ? 0 : parse(Int, p[23]), check = String(p[24]),
            )
        # Only save/read a result if algorithm and run matches (if they were given)
        (algorithm === nothing || r.algorithm == algorithm) && (run === nothing || r.run == run) && push!(rows, r)
    end
    return rows
end

# ======================================================================================================================
# Difference to the mean of the cases
# ======================================================================================================================
# Median of a vector
function median_of(v)
    sv = sort(v)
    n = length(sv)
    return isodd(n) ? sv[(n + 1) ÷ 2] : (sv[n ÷ 2] + sv[n ÷ 2 + 1]) / 2
end

# The observations that we use in the spread plot: leaves out the cases, flagged / failed / timed out observations and outliers (see the keyword arguments).
# Prints what is left out. The magnetization is |m| because the sign is arbitrary (Z2).
# A row fails if m is not finite; a vbPEPS row also if its cost f is not finite (CTMRG3D has no f).
function spread_points(rows; exclude_cases = String[], exclude_flagged = true, exclude_timed_out = true, outlier_tol = 0.1)
    reason(r) = if r.case in exclude_cases
        "case left out"
    elseif !(isfinite(r.m_re) && (r.algorithm != "vbPEPS" || isfinite(r.f)))
        "failed"
    elseif exclude_flagged && r.check != "ok"
        "flagged (check: $(r.check))"
    elseif exclude_timed_out && r.timed_out
        "timed out"
    else
        ""
    end
    kept = NamedTuple[]
    println("\n===== Spread plot: observations left out =====")
    for β in sort(unique(r.β for r in rows))
        at = NamedTuple[]
        for r in filter(r -> r.β == β, rows)
            why = reason(r)
            isempty(why) ? push!(at, r) : println("  β = $β, $(r.case): $why")
        end
        isempty(at) && continue
        med = median_of([hypot(r.m_re, r.m_im) for r in at])
        for r in at
            if abs(hypot(r.m_re, r.m_im) - med) > outlier_tol
                println("  β = $β, $(r.case): outlier, |m| = $(round(hypot(r.m_re, r.m_im); sigdigits = 4)) against median $(round(med; sigdigits = 4))")
            else
                push!(kept, r)
            end
        end
    end
    return kept
end

# One panel: |m| of every case minus the mean |m| of the cases that we use (absolute difference, for all β, so it also works where |m| is almost 0). Returns the plot (the script puts it in a figure).
# case_specs = [(name = "false_cold", label = "fixed env, cold", color = :royalblue, linestyle = :solid), ...]; spread_kwargs go to spread_points.
# β with fewer than 2 remaining cases are not shown. The mean is over the cases that are left per β, so it can change from β to β when a case is left out.
# Returns nothing when no β has 2 cases (compare_figure then leaves the panel out).
function plot_spread(rows, case_specs; spread_kwargs...)
    kept = spread_points(rows; spread_kwargs...)
    absm(r) = hypot(r.m_re, r.m_im)
    βs = Float64[]; means = Float64[]
    for β in sort(unique(r.β for r in kept))
        v = [absm(r) for r in kept if r.β == β]
        length(v) < 2 && continue
        push!(βs, β); push!(means, sum(v) / length(v))
    end
    isempty(βs) && return nothing

    # |m| of every case minus the mean, per β
    series = NamedTuple[]
    for c in case_specs
        pts = sort(filter(r -> r.case == c.name && r.β in βs, kept); by = r -> r.β)
        isempty(pts) && continue
        push!(series, (; name = c.name, label = c.label, color = c.color, linestyle = c.linestyle, βs = [r.β for r in pts], devs = [absm(r) - means[findfirst(==(r.β), βs)] for r in pts]))
    end
    # We set the limits of the axes ourselves from the data (otherwise hline!/vline! on an empty plot fix the axes to 0..2)
    ymax = max(1.15 * maximum([maximum(abs, s.devs) for s in series]; init = 0.0), 1.0e-6)
    βall = [r.β for r in rows]
    p = plot(; xlabel = "β", ylabel = "|m| of the case - mean", title = "difference to the mean (y-axis zoomed to ±$(round(ymax; sigdigits = 2)))", legend = false,
        ylims = (-ymax, ymax), xlims = (minimum(βall) - 0.02, maximum(βall) + 0.02))
    for s in series
        plot!(p, s.βs, s.devs; color = s.color, linestyle = s.linestyle, marker = :circle, markersize = 4, label = s.label)
    end
    hline!(p, [0.0]; color = :black, label = "")
    vline!(p, [βc_ising]; color = :gray, linestyle = :dot, label = "")
    return p
end