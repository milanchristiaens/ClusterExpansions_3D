# Comparison of the vbPEPS cases for the 3D Ising model (CE + variational boundary PEPS), g = 0: start (BP start, start rule, warm, old k20) with the fixed environment (differentiate_environment = false), on the same CE PEPOs read from the PEPO file.
# Every observation is appended to data/profiling/comparing/ising_model_3D_CE_results.csv; the plots and settings go to a new run folder in data/profiling/comparing/ising_model_3D_CE_vbPEPS_compare/, and with REPLOT_DIR we only redo the plots of an earlier run.
# Two implementations (VBPEPS_IMPL): :pepskit (ClusterExpansions.bpeps_optimize on PEPSKit 0.8.1, environment of the clone) and :betterpepskit (Lander's BetterPEPSKit, environment development/fast_vbpeps, which has no Plots).
# Note on m: at g = 0 the exact <σᶻ> is 0 below βc (Z2 symmetry) and has an arbitrary sign above βc, so we plot |m|.

ENV["GKSwstype"] = "nul"     # no plot window: the plots are only saved to a file

# Which environment: development/fast_vbpeps (BetterPEPSKit) or the ClusterExpansions environment of the clone
const IN_FAST_ENV = basename(dirname(Base.active_project())) == "fast_vbpeps"

using TensorKit
using TimerOutputs
using Random
using LinearAlgebra
using JLD2
if IN_FAST_ENV
    # the vbPEPS of BetterPEPSKit (module FastBpeps); C4vCTMRG and RotateReflect below come from BetterPEPSKit
    include(joinpath(@__DIR__, "..", "..", "fast_vbpeps", "fast_bpeps.jl"))
    using BetterPEPSKit
    const to = FastBpeps.to           # the timer of FastBpeps
else
    using TensorKitTensors
    using MPSKit
    using PEPSKit
    using ClusterExpansions
    using Plots
    const to = ClusterExpansions.to   # the timer that the package code writes to
end

# The helper functions of this script, in ../tools/:
#   timing_io.jl:    timer_rows, write_timer_csv, read_timer_csv, new_run_dir, existing_run_dir
#   timing_plots.jl: make_timing_phases_plot, make_timing_self_plot, ...
#   compare_tools.jl: check_cost, obs_seconds_allowed, ising_results_file, append_ising_row, read_ising_results, plot_spread, ...
#   pepo_files.jl (development/initial_pepos/): load_pepos, load_bpeps_tensors, psi0_seed (the PEPO file of stage 1, ising_model_3D_CE_pepos.jl)
# (timing_plots.jl loads Plots: only in the ClusterExpansions environment)
include(joinpath(@__DIR__, "..", "tools", "timing_io.jl"))
IN_FAST_ENV || include(joinpath(@__DIR__, "..", "tools", "timing_plots.jl"))
include(joinpath(@__DIR__, "..", "tools", "compare_tools.jl"))
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "pepo_files.jl"))
# Talapov-Blöte, Bethe and the MC points of development/reference/ising_3d_mc.jl in the magnetization plot (plots only in the ClusterExpansions environment)
IN_FAST_ENV || include(joinpath(@__DIR__, "..", "..", "reference", "ising_3d_reference.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
# Profile: which machine and which run (the Hortense job scripts set CE_COMPARE_PROFILE; without it we use :laptop)
#   :laptop  Milan's laptop, julia -t 4: 1 h per case (4 core hours)
#   :pilot   Hortense, dimension pilot (:betterpepskit): 1 β near βc, the two cold cases, 1 h each on 3 cores; one job per candidate (CE_COMPARE_DIMS)
#   :timing  Hortense, fast against slow: (27, 3, 3), 1 β near βc, the cold case, 30 min on 4 cores, one job per implementation
#   :hpc     Hortense, the full run: all β, 21.3 h per case on 3 cores (64 core hours); one job per case (CE_COMPARE_CASES)
#   :equal   Hortense, fast against slow with converged results: (14, 2, 2), all β, the cold case, at most 720 s per β, 4 cores; one job per implementation
# The same core budget per case as the CTMRG3D compare (cores × time): 64 core hours each on Hortense, 4 cores and 1 h on the laptop
# dims = (chienv, chipeps, D_CE). HPC_DIMS (the dims of :timing and :hpc) is the choice of the dimension pilot
# Threads: vbPEPS works with small tensors, so every core is one Julia thread with 1 BLAS thread
const PROFILE = Symbol(get(ENV, "CE_COMPARE_PROFILE", "laptop"))
const β_ALL = [0.15, 0.21, 0.22, 0.225, 0.2275, 0.23, 0.24, 0.25, 0.35]   # one point deep in each phase and five around βc ≈ 0.2217 (the finite-χ transition is shifted and smeared)
const β_PILOT = [0.19, 0.22, 0.25]                    # the β of the pilots: paramagnet, just below βc (the slowest point), ordered
const CASES_ALL = ["false_cold_bp", "false_cold", "false_warm", "false_cold_k20"]
const HPC_DIMS = (32, 3, 3)                          # dims of :hpc: set to the choice of the pilot
const PROFILES = Dict(
    :laptop => (; dims = (14, 2, 2), β_obs = β_ALL, cases = CASES_ALL, run_budget_s = 3600.0, max_seconds_obs = 1200.0, min_seconds_obs = 60.0,
                julia_threads = 4, blas_threads = 1),
    :pilot  => (; dims = (32, 3, 3), β_obs = β_PILOT, cases = ["false_cold_bp"], run_budget_s = 3600.0, max_seconds_obs = 3600.0, min_seconds_obs = 60.0,
                julia_threads = 3, blas_threads = 1),
    :timing => (; dims = (27, 3, 3), β_obs = [0.21], cases = ["false_cold_bp"], run_budget_s = 1800.0, max_seconds_obs = 1800.0, min_seconds_obs = 60.0,
                julia_threads = 4, blas_threads = 1),
    :equal  => (; dims = (14, 2, 2), β_obs = β_ALL, cases = ["false_cold_bp"], run_budget_s = 4200.0, max_seconds_obs = 1200.0, min_seconds_obs = 60.0,
                julia_threads = 4, blas_threads = 1),
    :hpc    => (; dims = HPC_DIMS, β_obs = β_ALL, cases = CASES_ALL, run_budget_s = 76800.0, max_seconds_obs = 25600.0, min_seconds_obs = 60.0,
                julia_threads = 3, blas_threads = 1),
)
haskey(PROFILES, PROFILE) || error("unknown profile :$PROFILE (CE_COMPARE_PROFILE): use laptop, pilot, timing, equal or hpc")
const P = PROFILES[PROFILE]
# Which PEPO (environment variable CE_COMPARE_PEPO, as in the CTMRG3D compare): ce (default, the CE PEPOs) or exact (the file of the exact PEPOs of stage 1,
# bond dimension 2, so D_CE of the dims must be 2; the setting column of the results file then ends in _exactpepo)
const PEPO_KIND = Symbol(lowercase(get(ENV, "CE_COMPARE_PEPO", "ce")))
PEPO_KIND in (:ce, :exact) || error("CE_COMPARE_PEPO = $PEPO_KIND: use ce or exact")
# Optional changes of the profile for one job, as in the CTMRG3D compare (Hortense: qsub -v CE_COMPARE_...=...):
#   CE_COMPARE_BETAS      the β of the observations, separated by _ (for example 0.21_0.225)
#   CE_COMPARE_BUDGET_S   seconds for the case, and also the most one observation may use
#   CE_COMPARE_MAXITER    the most LBFGS iterations per observation (optimizer_maxiter of base_kwargs; default 200)
#   CE_COMPARE_BOUNDARY_MAXITER, CE_COMPARE_BOUNDARY_VERBOSITY   boundary_maxiter (default 300) and boundary_verbosity (default 1) of base_kwargs
#   CE_COMPARE_OPTIMIZER_TOL, CE_COMPARE_GRADIENT_TOL   optimizer_tol (default 1e-5) and gradient_tol (default 1e-6) of base_kwargs
#   CE_COMPARE_GUARD_EVERY   a fresh check every so many iterations (the guard of FastBpeps.bpeps_optimize; default BP_GUARD_EVERY for the BP start, 0 = off for the others)
const OVERRIDES = [n for n in ("CE_COMPARE_BETAS", "CE_COMPARE_BUDGET_S", "CE_COMPARE_MAXITER", "CE_COMPARE_PEPO", "CE_COMPARE_BOUNDARY_MAXITER",
                               "CE_COMPARE_BOUNDARY_VERBOSITY", "CE_COMPARE_GUARD_EVERY", "CE_COMPARE_OPTIMIZER_TOL", "CE_COMPARE_GRADIENT_TOL") if haskey(ENV, n)]
const BP_GUARD_EVERY = 50
guard_every(name) = haskey(ENV, "CE_COMPARE_GUARD_EVERY") ? parse(Int, ENV["CE_COMPARE_GUARD_EVERY"]) : bp_case(name) ? BP_GUARD_EVERY : 0
BLAS.set_num_threads(P.blas_threads)
Threads.nthreads() == P.julia_threads || @warn "Profile :$PROFILE expects julia -t $(P.julia_threads), but Threads.nthreads() = $(Threads.nthreads())"

const T = Float64
const spin_symmetry = Trivial
const J = 1.0
const g = 0.0
# chienv above the bond of the three-layer network (chipeps * D_CE * chipeps); the laptop keeps D_CE = 2; on Hortense D_CE = 3, the same as CTMRG3D
const chienv, chipeps, D_CE = compare_dims(P.dims)
PEPO_KIND === :exact && D_CE != 2 && error("CE_COMPARE_PEPO = exact has bond dimension 2: choose dims with D_CE = 2 (for example CE_COMPARE_DIMS = 27_3_2), not $D_CE")
const Δβ_iter = 0.0025
# The β values of the observations (increasing; for the CE PEPOs multiples of Δβ_iter, the exact PEPOs only need to be in their file): from the profile
const β_obs = env_override("CE_COMPARE_BETAS", parse_betas, P.β_obs)

const SEED_BASE = 1000              # observation i uses Random.seed!(SEED_BASE + i), the same in all cases
const BETA_C = 0.2217               # warm cases: a β closer than WARM_WINDOW to BETA_C starts cold (nothing = always warm)
const WARM_WINDOW = 0.02

# Time limits (seconds). Total of the run is about: compile of `true` (~6000 s) + compile of `false` (a few minutes) + 4 * RUN_BUDGET_S (+ at most one cost-function call overshoot per observation).
# For a comparison with CTMRG3D at the same core budget, (cores × RUN_BUDGET_S) must be the same in both compare scripts (see the profiles).
const RUN_BUDGET_S = env_override("CE_COMPARE_BUDGET_S", s -> parse(Float64, s), P.run_budget_s)           # per case (laptop 1 h on 4 cores; Hortense 21.3 h on 3 cores = the core budget of CTMRG3D)
# The most one observation may use, also: MAX_OBS_FACTOR × the fair share RUN_BUDGET_S / length(β_obs), so that β near βc that do not converge do not leave the last β almost nothing
const MAX_OBS_FACTOR = 1.2
const MAX_SECONDS_OBS = min(env_override("CE_COMPARE_BUDGET_S", s -> parse(Float64, s), P.max_seconds_obs), MAX_OBS_FACTOR * RUN_BUDGET_S / length(β_obs))   # per observation (lowered further when the case budget is running out)
# Every observation gets at least MIN_OBS_FACTOR × the fair share, also when earlier ones used more (the case may then go over RUN_BUDGET_S),
# and never less than the profile's min_seconds_obs
const MIN_OBS_FACTOR = 0.5
const MIN_SECONDS_OBS = max(P.min_seconds_obs, MIN_OBS_FACTOR * RUN_BUDGET_S / length(β_obs))


# Implementation of vbPEPS (see the top of this file); the Hortense job scripts can set it with the environment variable CE_COMPARE_IMPL
#   :pepskit (the reference, PEPSKit 0.8.1, environment of the clone) or :betterpepskit (fast, BetterPEPSKit, environment development/fast_vbpeps/)
const VBPEPS_IMPL = Symbol(get(ENV, "CE_COMPARE_IMPL", "betterpepskit"))
VBPEPS_IMPL in (:pepskit, :betterpepskit) || error("VBPEPS_IMPL (CE_COMPARE_IMPL) must be pepskit or betterpepskit, got $VBPEPS_IMPL")
# Settings that only :betterpepskit uses:
#   sparse: block-Krylov decompositions (true) or dense eigh/SVD (false); truncation_window, truncation_rtol: the gap cut (truncgap);
#   gradient_maxiter, gradient_krylovdim: GMRES of ImplicitGradient (these two replace those of base_kwargs, which are for Arnoldi)
# sparse = true (block-Krylov) was faster at every size of <psi|O|psi> in check_vbpeps_decompositions.jl
const FAST_KWARGS = (; sparse = true, truncation_window = 4, truncation_rtol = 1.0e-3, gradient_maxiter = 20, gradient_krylovdim = 30)

# Settings of the vbPEPS (the same for all cases, except warm_start and differentiate_environment which are the 4 cases)
# C4v symmetric CTMRG: the CE PEPOs are symmetric under the cube rotations and reflections (rot_invariance = true in build_pepos, stage 1), and RotateReflect()
# keeps the boundary PEPS symmetric. Everything is Float64 (the element type of the PEPOs).
const base_kwargs = (;
    boundary_alg_type = C4vCTMRG, symmetrization = RotateReflect(),
    boundary_tol = 1.0e-8, boundary_maxiter = env_override("CE_COMPARE_BOUNDARY_MAXITER", s -> parse(Int, s), 300),   # the CTMRG error often stays at 1e-8 – 1e-6 (gap cut); a lower tol only runs to maxiter
    boundary_verbosity = env_override("CE_COMPARE_BOUNDARY_VERBOSITY", s -> parse(Int, s), 1),   # 3: the error of every boundary CTMRG iteration
    gradient_tol = env_override("CE_COMPARE_GRADIENT_TOL", s -> parse(Float64, s), 1.0e-6), gradient_maxiter = 5, gradient_krylovdim = 20,
    optimizer_memory = 64, optimizer_tol = env_override("CE_COMPARE_OPTIMIZER_TOL", s -> parse(Float64, s), 1.0e-5),
    optimizer_maxiter = env_override("CE_COMPARE_MAXITER", s -> parse(Int, s), 200),   # the time limit stops it before that if needed
    optimizer_verbosity = 2,
)

# (name, warm_start, differentiate_environment); the order matters: the `true` cases come last, because their compilation takes very long.
# The profile (or CE_COMPARE_CASES) chooses which of them we run.
# CE_COMPARE_XI = true (only betterpepskit): also the transfer spectra of the boundary of ⟨ψ|ψ⟩ and ⟨ψ|O|ψ⟩ (correlation length, for the extrapolation in χ) and the final ψ,
# one row per observation in XI_RESULTS_PATH and one file per observation in XI_STATES_DIR
const XI = get(ENV, "CE_COMPARE_XI", "false") == "true"
XI && !IN_FAST_ENV && error("CE_COMPARE_XI = true needs CE_COMPARE_IMPL = betterpepskit")
const XI_RESULTS_PATH = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "profiling", "comparing", "ising_model_3D_CE_vbpeps_xi.csv"))
const XI_STATES_DIR = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "profiling", "comparing", "vbpeps_states"))
const XI_HEADER = "run,case,beta,D_CE,chi_peps,chi_env,m,f,converged,grad,xi_psipsi,delta_psipsi,xi_psiOpsi,delta_psiOpsi,lambda_psipsi,lambda_psiOpsi"

# ξ = -1/ln|λ2|, δ = ln|λ2/λ3| of a spectrum λ (normalized, λ[1] = 1)
xi_delta(λ) = (-1 / log(abs(λ[2])), length(λ) > 2 ? log(abs(λ[2]) / abs(λ[3])) : NaN)
function append_xi_row(run, name, β, res, converged)
    mkpath(dirname(XI_RESULTS_PATH)); mkpath(joinpath(XI_STATES_DIR, run))
    with_results_lock(XI_RESULTS_PATH) do
        (isfile(XI_RESULTS_PATH) && filesize(XI_RESULTS_PATH) > 0) || open(io -> println(io, XI_HEADER), XI_RESULTS_PATH, "a")
        ξ2, δ2 = xi_delta(res.λ2); ξ3, δ3 = xi_delta(res.λ3)
        spec(λ) = join(string.(round.(abs.(λ); sigdigits = 10)), ";")
        open(io -> println(io, join((run, name, β, D_CE, chipeps, chienv, real(res.m), res.cost, converged, res.normgrad, ξ2, δ2, ξ3, δ3, spec(res.λ2), spec(res.λ3)), ",")), XI_RESULTS_PATH, "a")
    end
    jldsave(joinpath(XI_STATES_DIR, run, "$(name)_beta$(β).jld2"); psi = res.psi, β, chipeps, chienv, D_CE)
    return nothing
end

const RUN_CASES = compare_cases(P.cases, CASES_ALL)
const CASES = filter(c -> c[1] in RUN_CASES, [
    ("false_cold_bp", false, false),    # the default: one start from the BP start state (vbpeps_bp_start in ../tools/compare_tools.jl)
    ("false_cold", false, false),
    ("false_warm", true, false),
    ("false_cold_k20", false, false),   # the old method: one start after 20 power steps (vbpeps_k20_start in ../tools/compare_tools.jl)
])


# If REPLOT_DIR is the NAME of a run folder (for example "20261116_1500") in data/profiling/comparing/ising_model_3D_CE_vbPEPS_compare/,
# we only redo all the plots from the rows of that run in the results file and nothing else is run (no calculation, no compilation of the pullback).
# Leave it "" for a normal run.
REPLOT_DIR = ""

# Settings of the spread plot (|m| of every case minus the mean |m| of the cases, per β)
const SPREAD_EXCLUDE_CASES = String[]       # cases that we leave out completely, for example ["true_warm"]
const SPREAD_EXCLUDE_FLAGGED = false         # leave out observations that failed or whose check is not "ok" (unphysical f)
const SPREAD_EXCLUDE_TIMED_OUT = false      # leave out observations that were stopped by the time limit
const SPREAD_OUTLIER_TOL = 0.1             # leave out a point whose |m| differs more than this from the median |m| of the cases at the same β

# Settings of the timing plots (4 bars per section, one per case)
const TIMING_TOP = 4                     # number of sections in the self-time plot
const CASE_COLORS = Dict("false_cold_bp" => :darkgreen, "false_cold" => :steelblue, "false_warm" => :lightskyblue, "true_cold" => :firebrick, "true_warm" => :lightsalmon, "false_cold_k20" => :gray40)   # blue = fixed env, red = diff env, dark = cold, light = warm

# ======================================================================================================================
# One case
# ======================================================================================================================
function run_case(name, warm, diff, Os, pepsspace, envspace, obs, resultspath, outdir, run)
    # Os[i] = the input of observation i: the 3D PEPO (:pepskit) or the packed tensors (; O, M, starts) of the PEPO file (:betterpepskit)
    # name = e.g. "true_warm"

    @info "===== Case $name: warm_start = $warm, differentiate_environment = $diff, budget = $(RUN_BUDGET_S) s ====="
    reset_timer!(to)
    IN_FAST_ENV ? FastBpeps.reset_timer() : ClusterExpansions.reset_max_alloc!()
    kwargs = (; base_kwargs..., differentiate_environment = diff)
    state = nothing           # holds (psi, env2, env3) for the warm start
    # the columns of the results file that are the same for every observation of this case
    row_settings = (; algorithm = "vbPEPS", run, case = name, setting = (diff ? "diff_env_" : "fixed_env_") * String(VBPEPS_IMPL) * (PEPO_KIND === :exact ? "_exactpepo" : ""), warm, D_CE, chipeps, chienv,
                    dβ = Δβ_iter, budget_s= RUN_BUDGET_S)
    t_case = time()

    # Loop over all observations (at different β, using different O's)
    for i in eachindex(Os)
        β = β_obs[i]
        # Use same random seed in the different cases
        Random.seed!(SEED_BASE + i)
        
        # time we allow this observation: twice the fair share of the case budget that is left, between MIN_SECONDS_OBS and MAX_SECONDS_OBS
        # (length(Os) - i + 1 = observations left, including this one)
        allowed = obs_seconds_allowed(RUN_BUDGET_S, t_case, length(Os) - i + 1; min_s = MIN_SECONDS_OBS, max_s = MAX_SECONDS_OBS)

        # Start of observation
        t_obs = time()
        try
            # The actual optimisation (may be with warm start) and ⟨σᶻ⟩ on the converged state, with the implementation VBPEPS_IMPL
            # warm case: warm from the previous β, but cold near βc (warm_start_at in ../tools/compare_tools.jl)
            use_warm = warm && warm_start_at(β, BETA_C, WARM_WINDOW) && state !== nothing
            # the start rule of vbpeps_starts (compare_tools.jl): fresh-f check, retries and both cold starts near βc; the k20 cases: vbpeps_k20_start;
            # the BP cases: vbpeps_bp_start
            run_start(start, seconds) = ((r, st) = observe(name, i, Os[i], pepsspace, envspace, obs, start, state, seconds, kwargs); (; res = r, state = st))
            sel = k20_case(name) ? vbpeps_k20_start(run_start, allowed) : bp_case(name) ? vbpeps_bp_start(run_start, allowed) :
                  vbpeps_starts(run_start, β, BETA_C, allowed; warm = use_warm)
            res = sel.kept.res
            state = sel.kept.state
            IN_FAST_ENV && FastBpeps.copy_state!(name, state)
            # Total time of this observation (optimisation + observation)
            dt = time() - t_obs
            # See if f is realistic
            check = check_cost(β, res.cost) * (warm && !use_warm ? "; cold start near βc" : "") * check_m(β, real(res.m)) * "; " * sel.note *   # check_m: m below βc
                    (get(res, :guard_checks, 0) > 0 ? "; guard: $(res.guard_checks) checks" * (res.guard_stopped ? ", stopped" : "") : "")
            GC.gc()             # the garbage of the optimization (see memory_note in ../tools/compare_tools.jl); after dt, so not in the timings

            # Print/save result
            println("OBS $name β = $(round(β; digits = 6)): f = $(res.cost), calls = $(res.numfg), time = $(round(dt; digits = 1)) s, timed out = $(res.timed_out), m = $(res.m), ", check, "; ", memory_note())
            flush(stdout)       # the line is in the job log at once (also when the job is killed later)

            append_ising_row(resultspath; row_settings..., β, m = ComplexF64(res.m), f = res.cost, iters = res.numfg, timed_out = res.timed_out,
                             converged = !res.timed_out && res.normgrad <= kwargs.optimizer_tol, eps = res.normgrad, allowed_s = allowed, time_s = dt, check)
            XI && append_xi_row(run, name, β, res, !res.timed_out && res.normgrad <= kwargs.optimizer_tol)
        # Runs if anything inside the try block threw an error
        catch err
            # Time untill failure
            dt = time() - t_obs
            # Print/Save the result
            @error "OBS $name β = $(round(β; digits = 6)) failed" exception = (err, catch_backtrace())
            append_ising_row(resultspath; row_settings..., β, m = complex(NaN, NaN), allowed_s = allowed, time_s = dt, 
                             check = "ERROR: " * first(sprint(showerror, err), 150))

            # If warm, don't update state (reuse latest succesfull one)
        end
        # Force the log output to be writte now
        flush(stdout); flush(stderr)
    end

    @info "Case $name finished: $(round(time() - t_case; digits = 1)) s, peak memory of the process so far $(round(Sys.maxrss() / 2^30; digits = 2)) GiB"
    try
        write_timer_csv(joinpath(outdir, "timing_$(name).csv"), timer_rows(to))
    catch err
        @error "Writing the timer csv of $name failed" exception = (err, catch_backtrace())
    end

    # Force garbage collection between cases (releases memory)
    GC.gc()
    return nothing
end

# Warm-up: compile everything with tiny settings (not measured, nothing is saved)
function warmup(diff, Os, pepsspace, envspace, obs)
    @info "Warm-up (compilation) for differentiate_environment = $diff ($VBPEPS_IMPL): not measured"
    t0 = time()
    tiny = (; base_kwargs..., differentiate_environment = diff, optimizer_maxiter = 1, boundary_maxiter = 100)
    Random.seed!(SEED_BASE)
    # first call with a cold start, second call with a warm start, so that the warm-start path is compiled as well
    # (Os[min(2, end)]: also with a single β, as in the pilot)
    _, state = observe("warmup", 1, Os[1], pepsspace, envspace, obs, 0, nothing, Inf, tiny)
    IN_FAST_ENV && FastBpeps.copy_state!("warmup", state)
    observe("warmup", min(2, length(Os)), Os[min(2, end)], pepsspace, envspace, obs, :warm, state, Inf, tiny)
    @info "Warm-up for differentiate_environment = $diff took $(round(time() - t0; digits = 1)) s"
    GC.gc()
    @info "After the warm-up: " * memory_note()
    return nothing
end

# ======================================================================================================================
# One start of one observation with the implementation VBPEPS_IMPL: start = :warm (from state) or the number of power steps of a cold start
# (START_STEPS of pepo_files.jl) or :bp (the BP start, only :betterpepskit). Returns ((; cost, numfg, timed_out, normgrad, m, f_fresh), state for the next warm start).
# input = Os[i] (see run_case), β = β_obs[i]
# ======================================================================================================================
function observe(name, i, input, pepsspace, envspace, obs, start, state, allowed, kwargs)
    β = β_obs[i]
    cold = start !== :warm
    if VBPEPS_IMPL === :pepskit
        start === :bp && error("the BP start needs CE_COMPARE_IMPL = betterpepskit")
        # cold: the seed and power steps of the start states of the PEPO file, so bpeps_optimize makes the same start state as the one :betterpepskit gets
        cold && Random.seed!(psi0_seed(β, Δβ_iter))
        res = TimerOutputs.@timeit to "expectation_value (vbPEPS and observable)" begin
            result = ClusterExpansions.bpeps_optimize(input, pepsspace, envspace; state0 = cold ? nothing : deepcopy(state), maxiter_init = cold ? start : 0,
                                                      max_seconds = allowed, kwargs...)
            (; result, m = ClusterExpansions.bpeps_observables(input, [obs], result)[1])
        end
        r = res.result
        f_fresh = k20_case(name) ? NaN : ClusterExpansions.bpeps_fresh_cost(input, r.psi, envspace; kwargs...)
        # (psi, env2, env3) for the warm start of the next observation (also after a timeout)
        return (; cost = r.cost, numfg = r.numfg, timed_out = r.timed_out, normgrad = r.normgradhistory === nothing ? NaN : last(r.normgradhistory), m = res.m,
                f_fresh), (r.psi, r.env2, r.env3)
    end

    # :betterpepskit: the 2D tensors O and M and (cold start) the start state come from the PEPO file; FastBpeps keeps the states itself:
    # every start under its own key name#start, the kept one is copied to name (the warm start of the next β)
    fast_kw = (; boundary_c4v = kwargs.boundary_alg_type === C4vCTMRG, symmetric = kwargs.symmetrization !== nothing,
               boundary_tol = kwargs.boundary_tol, boundary_maxiter = kwargs.boundary_maxiter, boundary_verbosity = kwargs.boundary_verbosity,
               gradient_tol = kwargs.gradient_tol, optimizer_memory = kwargs.optimizer_memory, optimizer_tol = kwargs.optimizer_tol,
               optimizer_maxiter = kwargs.optimizer_maxiter, optimizer_verbosity = get(kwargs, :optimizer_verbosity, 0),
               differentiate_environment = kwargs.differentiate_environment, max_seconds = Float64(allowed), guard_every = guard_every(name), FAST_KWARGS...)
    key = "$name#$(start_name(start))"
    psi0 = cold ? start_state(input, start) : nothing
    res = FastBpeps.run_observation(key, input.O, input.M, psi0, dim(pepsspace), dim(envspace);
                                    warm = !cold, warm_from = name, seed = rand(1:typemax(Int32)), fresh_check = !k20_case(name), spectra = XI, fast_kw...)
    return res, key
end

# ======================================================================================================================
# Summary table and plots (from the rows of this run in the results file)
# ======================================================================================================================
function print_summary(rows)
    println("\n===== Summary per case =====")
    println(rpad("case", 12), rpad("n obs", 7), rpad("total time (s)", 16), rpad("calls", 8), rpad("timed out", 11), "failed")
    for (name, _, _) in CASES
        sub = filter(r -> r.case == name, rows)
        isempty(sub) && continue
        println(rpad(name, 12), rpad(length(sub), 7), rpad(round(sum(r.time_s for r in sub); digits = 1), 16), rpad(sum(r.iters for r in sub), 8),
                rpad(count(r -> r.timed_out, sub), 11), count(r -> !isfinite(r.f), sub))
    end
    println("\n===== m (real part) per β =====")
    βs = sort(unique(r.β for r in rows))
    println(rpad("β", 8), join([rpad(name, 14) for (name, _, _) in CASES]))
    for β in βs
        line = rpad(round(β; digits = 3), 8)
        for (name, _, _) in CASES
            r = filter(r -> r.case == name && r.β == β, rows)
            line *= rpad(isempty(r) ? "-" : string(round(r[1].m_re; sigdigits = 4)), 14)
        end
        println(line)
    end
    return nothing
end

# One line per case in the panel p: y(r) of every observation r of the case, sorted by β, and a cross where the observation timed out.
# Colour: differentiate_environment, line style: warm start (dashed) or cold start (solid). labelled = true puts the cases in the legend of this panel.
colour(diff) = diff ? :crimson : :royalblue
style(warm) = warm ? :dash : :solid
function plot_cases!(p, rows, y; labelled = false)
    for (name, warm, diff) in CASES
        sub = sort(filter(r -> r.case == name, rows); by = r -> r.β)
        isempty(sub) && continue
        βs = [r.β for r in sub]
        ys = [y(r) for r in sub]
        plot!(p, βs, ys; color = colour(diff), linestyle = style(warm), marker = :circle, markersize = 4, label = labelled ? case_label(name, warm, diff) : "")
        idx = findall(r -> r.timed_out, sub)
        isempty(idx) || scatter!(p, βs[idx], ys[idx]; color = colour(diff), markershape = :xcross, markersize = 5, markerstrokewidth = 1, label = "")
    end
    return p
end

# The three panels. The difference panel (|m| of every case minus the mean of the cases) is plot_spread in compare_tools.jl.
function plot_magnetization(rows)
    p = plot(; xlabel = "β", ylabel = "|⟨σᶻ⟩|", title = "magnetization (g = 0: 0 below βc)", legend = :topleft)
    plot_cases!(p, rows, r -> hypot(r.m_re, r.m_im); labelled = true)
    plot_ising_references!(p, minimum(r.β for r in rows), maximum(r.β for r in rows))
    vline!(p, [βc_ising]; color = :gray, linestyle = :dot, label = "")
    return p
end

function plot_time(rows)
    p = plot(; xlabel = "β", ylabel = "time per observation (s)", title = "time", yscale = :log10, legend = :outertopright)
    plot_cases!(p, rows, r -> max(r.time_s, 1.0e-1); labelled = true)
    return p
end

function plot_cost(rows)
    p = plot(; xlabel = "β", ylabel = "f = -log(λ)", title = "cost (bounds: -(ln 2 + 3β) ≤ f ≤ -3β)", legend = false)
    plot_cases!(p, rows, r -> r.f)
    βline = sort(unique(r.β for r in rows))
    plot!(p, βline, -3 .* βline; color = :black, linestyle = :dot, label = "")
        plot!(p, βline, -(log(2) .+ 3 .* βline); color = :black, linestyle = :dot, label = "")
    vline!(p, [βc_ising]; color = :gray, linestyle = :dot, label = "")
    return p
end

# The two figures (each with two panels next to each other)
# (the dimensions of the rows themselves: a replot can be made with another profile)
figure_title(rows) = "vbPEPS ($(split(replace(rows[1].setting, "_exactpepo" => ""), '_')[end])): χpeps = $(rows[1].chipeps), χenv = $(rows[1].chienv), D_CE = $(rows[1].D_CE)" *
                     "$(endswith(rows[1].setting, "_exactpepo") ? " (exact PEPO)" : ""), g = $g, C4v CTMRG\n(cross = timed out; dotted gray = βc)"

# Figure 1: magnetization (left) and the difference of |m| of every case to the mean of the cases (right)
function make_magnetization_figure(rows, outdir, spread_specs)
    p_dev = plot_spread(rows, spread_specs; exclude_cases = SPREAD_EXCLUDE_CASES, exclude_flagged = SPREAD_EXCLUDE_FLAGGED, exclude_timed_out = SPREAD_EXCLUDE_TIMED_OUT,
        outlier_tol = SPREAD_OUTLIER_TOL)
    plt = compare_figure([plot_magnetization(rows), p_dev], figure_title(rows))   # without p_dev (nothing) when no β has two cases
    save_figure(plt, joinpath(outdir, "compare_vbpeps_magnetization.png"))
    return nothing
end

# Figure 2: time per observation (left) and cost f (right)
function make_cost_time_figure(rows, outdir)
    plt = compare_figure([plot_time(rows), plot_cost(rows)], figure_title(rows))
    save_figure(plt, joinpath(outdir, "compare_vbpeps_cost_time.png"))
    return nothing
end

# Label, colour and line style of a case in all plots (colour: differentiate_environment, line style: warm start)
case_label(name, warm, diff) = "$(diff ? "diff env" : "fixed env"), $(warm ? "warm" : "cold")" * (bp_case(name) ? ", BP start" : k20_case(name) ? ", k20" : "")

# All plots; each one in its own try, so that a failing plot does not stop the others
function make_all_plots(rows, outdir)
    spread_specs = [(; name, label = case_label(name, warm, diff), color = diff ? :crimson : :royalblue, linestyle = warm ? :dash : :solid) for (name, warm, diff) in CASES]
    timing_specs = [(; name, label = case_label(name, warm, diff), color = CASE_COLORS[name]) for (name, warm, diff) in CASES]
    plots = [
        "compare_vbpeps_magnetization.png" => () -> make_magnetization_figure(rows, outdir, spread_specs),
        "compare_vbpeps_cost_time.png" => () -> make_cost_time_figure(rows, outdir),
        "compare_vbpeps_timing_phases.png" => () -> make_timing_phases_plot(outdir, timing_specs; label = "vbPEPS, 4 cases", file_prefix = "compare_vbpeps"),
        "compare_vbpeps_timing_self.png" => () -> make_timing_self_plot(outdir, timing_specs; label = "vbPEPS, 4 cases", file_prefix = "compare_vbpeps", top = TIMING_TOP),
    ]
    for (file, makeplot) in plots
        try
            makeplot()
            @info "Plot saved: $(joinpath(outdir, file))"
        catch err
            @error "Plot $file failed, the data is in $ISING_RESULTS_PATH (set REPLOT_DIR to retry)" exception = (err, catch_backtrace())
        end
    end
    return nothing
end

# ======================================================================================================================
# Main
# ======================================================================================================================
function main()
    # Replot mode if run was already done, then it just reprints/replots the stored results
    if !isempty(REPLOT_DIR)
        IN_FAST_ENV && error("REPLOT_DIR needs Plots: run this script in the ClusterExpansions environment (julia --project=. <this file>)")
        plotdir = existing_run_dir(@__FILE__, REPLOT_DIR)
        rows = read_ising_results(; algorithm = "vbPEPS", run = REPLOT_DIR)
        isempty(rows) && error("no vbPEPS rows of run $REPLOT_DIR in $ISING_RESULTS_PATH")
        print_summary(rows)
        make_all_plots(rows, plotdir)
        return nothing
    end

    # The implementation must fit the environment (see the top of this file)
    (VBPEPS_IMPL === :betterpepskit) == IN_FAST_ENV || error("VBPEPS_IMPL = :$VBPEPS_IMPL needs " *
        (IN_FAST_ENV ? "the ClusterExpansions environment: julia --project=. <this file>" : "the BetterPEPSKit environment: julia --project=development/fast_vbpeps <this file>"))

    # Create the output folder (named by the current date/time; this name is the run in the results file) and the results file if it is not there yet
    t_run = time()
    outdir = compare_run_dir(@__FILE__)
    run = basename(outdir)
    resultspath = ising_results_file()

    # Write Julia version, threads and all settings to the file (appended: the parallel jobs of one run write into the same folder)
    open(joinpath(outdir, "settings.txt"), "a") do io
        println(io, "PROFILE = $PROFILE, Julia $(VERSION), threads = $(Threads.nthreads()), BLAS threads = $(BLAS.get_num_threads()), host = $(gethostname()), " *
                    "environment = $(Base.active_project())")
        println(io, "J = $J, g = $g, D_CE = $D_CE, chipeps = $chipeps, chienv = $chienv, Δβ_iter = $Δβ_iter, β_obs = $β_obs")
        isempty(OVERRIDES) || println(io, "changed for this job: ", join(["$n = $(ENV[n])" for n in OVERRIDES], ", "))
        println(io, "PEPO = $PEPO_KIND", PEPO_KIND === :exact ? " (the exact file of stage 1, bond dimension 2)" : " (CE, PEPO file)")
        println(io, "SEED_BASE = $SEED_BASE, RUN_BUDGET_S = $RUN_BUDGET_S, MAX_SECONDS_OBS = $MAX_SECONDS_OBS (MAX_OBS_FACTOR = $MAX_OBS_FACTOR), MIN_SECONDS_OBS = $MIN_SECONDS_OBS")
        println(io, "VBPEPS_IMPL = $VBPEPS_IMPL", VBPEPS_IMPL === :betterpepskit ? ", FAST_KWARGS = $FAST_KWARGS" : "")
        println(io, "BP start: BP_START_NOISE = $BP_START_NOISE, BP_START_SEED = $BP_START_SEED, BP_GUARD_EVERY = $BP_GUARD_EVERY")
        println(io, "START_STEPS = $START_STEPS, VBPEPS_CHECK_TOL = $VBPEPS_CHECK_TOL, VBPEPS_K1_WINDOW = $VBPEPS_K1_WINDOW (βc = $BETA_C)")
        println(io, "base_kwargs = $base_kwargs")
        println(io, "cases = $CASES")
    end
    @info "Output directory: $outdir, results file: $resultspath (run = $run)"
    @info "PROFILE = $PROFILE, Threads.nthreads() = $(Threads.nthreads()), BLAS threads = $(BLAS.get_num_threads()), VBPEPS_IMPL = $VBPEPS_IMPL"
    @info memory_info()
    isempty(OVERRIDES) || @info "Changed for this job: β_obs = $β_obs, RUN_BUDGET_S = $RUN_BUDGET_S, MAX_SECONDS_OBS = $MAX_SECONDS_OBS, optimizer_maxiter = $(base_kwargs.optimizer_maxiter), PEPO = $PEPO_KIND"
    # Define the virtual spaces and the observable (:pepskit; :betterpepskit has M = the tensor of σᶻ in the PEPO file)
    pepsspace = ℂ^chipeps
    envspace = ℂ^chienv
    obs = IN_FAST_ENV ? nothing : SpinOperators.σᶻ(T, spin_symmetry)

    # The PEPOs of stage 1 (ising_model_3D_CE_pepos.jl): the 3D PEPOs (:pepskit) or the packed 2D tensors and start states (:betterpepskit)
    Os = IN_FAST_ENV ? load_bpeps_tensors(β_obs, Δβ_iter, D_CE, J, g, chipeps; kind = PEPO_KIND) :
                       load_pepos(β_obs, Δβ_iter, D_CE, J, g; kind = PEPO_KIND)
    @info "$(PEPO_KIND === :exact ? "EXACT" : "CE") PEPOs read from $(pepo_file(D_CE, Δβ_iter, J, g; kind = PEPO_KIND))"

    # compile and run, `false` first and `true` last
    # Compiled remembers wether warm-up has been done (for both false and true env)
    compiled = Dict(false => false, true => false)
    for (name, warm, diff) in CASES
        if !compiled[diff]
            try
                warmup(diff, Os, pepsspace, envspace, obs)
            catch err
                @error "Warm-up for differentiate_environment = $diff failed (we continue)" exception = (err, catch_backtrace())
            end
            # Update compiled to show that the diff= has been compiled
            compiled[diff] = true
        end
        try
            run_case(name, warm, diff, Os, pepsspace, envspace, obs, resultspath, outdir, run)
        catch err
            @error "Case $name failed" exception = (err, catch_backtrace())
        end
    end

    rows = read_ising_results(resultspath; algorithm = "vbPEPS", run)
    print_summary(rows)
    if IN_FAST_ENV
        @info "No plots in this environment: set REPLOT_DIR = \"$run\" and run this script in the ClusterExpansions environment (julia --project=. <this file>)"
    else
        make_all_plots(rows, outdir)
    end
    @info "Total time of the run: $(round((time() - t_run) / 3600; digits = 2)) h"
    return nothing
end

main()