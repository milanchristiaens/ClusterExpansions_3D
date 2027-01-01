# Variants of the vbPEPS: which of them find the right state, how much do their runs differ, and how long do they take?
#   the versions that we used: sander, lander, lander_bp and ours
#   ours_term: ours, with the gradient that also contains the derivative of the environments
#   start_*: ours, from other start states (random after 0, 1 or 20 power steps, Nishino-Okunishi, ones)
# Every variant runs for every β and several seeds with the same time limit. It gets its own job (CE_VERSION), because sander needs the ClusterExpansions environment and the others development/fast_vbpeps.
# CE_VERSION = starts makes the random start states, and has to run first.
# The versions go to data/checks/vbpeps/check_vbpeps_versions/<model>/, ours_term to check_vbpeps_diff_env and the starts to check_vbpeps_starts (CE_PART = versions, term or starts):
# results.csv (one row per run, compile_s is the time of the compilation) and results_traces.csv (f against the time).

const WHICH = get(ENV, "CE_VERSION", "ours")
const RANDOM_STARTS = Dict("sander" => 20, "lander" => 20, "start_k0" => 0, "start_k1" => 1, "start_k20" => 20)     # the power steps of their random start states
const FAST_VERSIONS = ("lander", "lander_bp", "ours", "ours_term", "start_k0", "start_k1", "start_k20", "start_nishino", "start_ones")
const VERSIONS = ("sander", FAST_VERSIONS...)
WHICH in ("starts", VERSIONS...) || error("CE_VERSION = $WHICH: choose starts, $(join(VERSIONS, ", "))")
const IN_FAST_ENV = basename(dirname(Base.active_project())) == "fast_vbpeps"
IN_FAST_ENV == (WHICH in FAST_VERSIONS) || error("$WHICH needs the other environment: --project=. for starts and sander, --project=development/fast_vbpeps for the others")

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
# Settings (a job may pass CE_MODEL, CE_DIMS, CE_BETAS, CE_SEEDS, CE_MAX_SECONDS and CE_CORES)
# ======================================================================================================================
const MODEL = get(ENV, "CE_MODEL", "tfim_g0")
const M = model_settings(MODEL)
const chienv, chipeps = job_dims((12, 2))
const BETAS = parse_betas(get(ENV, "CE_BETAS", "0.2_0.21_0.215_0.22_0.2225_0.225_0.23_0.25"))
const SEEDS = 1:env_override("CE_SEEDS", s -> parse(Int, s), 5)
const MAX_SECONDS = env_override("CE_MAX_SECONDS", s -> parse(Float64, s), 1200.0)    # time limit of one run
const CORES = env_override("CE_CORES", s -> parse(Int, s), Threads.nthreads())
const POWER_STEPS = parse.(Int, split(get(ENV, "CE_POWER_STEPS", "20"), '_'))     # the random start states that CE_VERSION = starts makes

# All variants: real tensors, C4v symmetry, and (except ours_term) a gradient with fixed environments (differentiate_environment = false).
# The same for the first three versions: the LBFGS stops at the gradient or the time limit
const OLD_KWARGS = (; boundary_tol = 1.0e-8, boundary_maxiter = 400, boundary_verbosity = 0, optimizer_memory = 64, optimizer_tol = 1.0e-5, optimizer_maxiter = 1000, optimizer_verbosity = 1,
                    differentiate_environment = false)
# lander: block-Krylov decompositions, a cut in a gap of the spectrum, and start environments grown from a product state. No preconditioner, guard or extra stops
const LANDER_KWARGS = (; VBPEPS_KWARGS..., OLD_KWARGS..., precondition = false, stall_tol = 0.0, jump_min = Inf, guard_every = 0)
# ours: the settings of run_vbpeps.jl
const OUR_KWARGS = (; VBPEPS_KWARGS..., boundary_verbosity = 0, optimizer_verbosity = 1, guard_every = GUARD_EVERY, differentiate_environment = WHICH == "ours_term")

# ======================================================================================================================
# The files
# ======================================================================================================================
const PART = get(ENV, "CE_PART", WHICH == "ours_term" ? "term" : startswith(WHICH, "start_") ? "starts" : "versions")
const OUT_DIR = mkpath(model_data_dir("checks/vbpeps/" * Dict("versions" => "check_vbpeps_versions", "term" => "check_vbpeps_diff_env", "starts" => "check_vbpeps_starts")[PART], M.name))
const RUN = get(ENV, "CE_RUN", Libc.strftime("%Y%m%d_%H%M", time()))
starts_file(steps) = joinpath(OUT_DIR, "starts_chipeps$chipeps" * (steps == 20 ? "" : "_k$steps") * ".jld2")

# rows: vectors of values; jobs that run at the same time write to the same file
store(name, header, rows) = put_rows(joinpath(OUT_DIR, name), header, [join(csv_field.(r), ",") for r in rows]; key = ("version", "chi_env", "chi_peps", "beta", "seed"))

# ======================================================================================================================
# The start states and one run
# ======================================================================================================================
function make_starts()
    for steps in POWER_STEPS
        starts = Dict{String, Any}()
        for (β, PEPO) in zip(BETAS, load_pepos(MODEL, BETAS)), seed in SEEDS
            O = ClusterExpansions.bpeps_pepo_tensor(PEPO)
            Random.seed!(psi0_seed(β, M.dbeta) + 10_000 * seed)
            starts["$β/$seed"] = pack_tensor(ClusterExpansions.bpeps_initial_state(O, InfinitePEPO(O), ℂ^chipeps; maxiter_init = steps)[1, 1])
        end
        # we add them to those that are already in the file. First a temporary file and then a new name, so a job that reads the file never sees half of one
        with_results_lock(starts_file(steps)) do
            isfile(starts_file(steps)) && (starts = merge(JLD2.load(starts_file(steps), "starts"), starts))
            tmp = replace(starts_file(steps), r"\.jld2$" => "_tmp.jld2")
            JLD2.save(tmp, "starts", starts)
            mv(tmp, starts_file(steps); force = true)
        end
        @info "$(length(starts)) start states in $(starts_file(steps))"
    end
    return nothing
end

# The other start states. BP and Nishino-Okunishi get the same noise (its seed is seed), so they differ only in the vector:
# BP: one layer, closed with the BP message; Nishino-Okunishi: one layer, closed with a random vector; ones: all elements equal, without noise
function other_start(input, seed)
    WHICH == "start_nishino" && return bp_start_state(input, chipeps; seed, message = randn(Random.Xoshiro(1000 + seed), input.O.cod[2][1]))
    start = bp_start_state(input, chipeps; seed)
    WHICH == "start_ones" || return start
    data = ones(size(start.data))
    return (; start.cod, start.dom, data = data / norm(data))
end

# sander: dense decompositions and random start environments. PEPO: the 3D PEPO; m: the order parameter. Returns (; f, m, f_fresh, calls, timed_out, normgrad, history)
function run_sander(PEPO, start, seed, max_seconds; kwargs...)
    Random.seed!(seed)
    kw = (; boundary_alg_type = C4vCTMRG, symmetrization = RotateReflect(), OLD_KWARGS..., kwargs...)
    psi = PEPSKit.peps_normalize(PEPSKit.symmetrize!(InfinitePEPS(unpack_tensor(start)), kw.symmetrization))
    T = InfinitePEPO(ClusterExpansions.bpeps_pepo_tensor(PEPO))
    alg = kw.boundary_alg_type(; tol = kw.boundary_tol, maxiter = kw.boundary_maxiter, verbosity = 0)
    env2, env3 = (ClusterExpansions.bpeps_initial_environment(alg, n, ℂ^chienv) for n in (InfiniteSquareNetwork(psi), InfiniteSquareNetwork(psi, T)))
    r = ClusterExpansions.bpeps_optimize(PEPO, ℂ^chipeps, ℂ^chienv; state0 = (psi, env2, env3), max_seconds, kw...)
    m = order_parameter(M, real.(ClusterExpansions.bpeps_observables(PEPO, model_observables(M), r))...)
    f_fresh = ClusterExpansions.bpeps_fresh_cost(PEPO, r.psi, ℂ^chienv; kw.boundary_alg_type, kw.boundary_tol, kw.boundary_maxiter)
    return (; f = r.cost, m, f_fresh, calls = r.numfg, r.timed_out, normgrad = r.normgradhistory === nothing ? NaN : last(r.normgradhistory), r.history)
end

# input: a row of load_bpeps_tensors
function run_fast(input, start, seed, max_seconds; kwargs...)
    psi0 = start === nothing ? other_start(input, seed) : start
    kw = (; (WHICH in ("lander", "lander_bp") ? LANDER_KWARGS : OUR_KWARGS)..., kwargs...)
    r = FastBpeps.run_observation("versions", input.O, input.M, psi0, chipeps, chienv; warm = false, seed, fresh_check = true, max_seconds, kw...)
    return (; f = r.cost, m = order_parameter(M, real.(r.m)...), r.f_fresh, calls = r.numfg, r.timed_out, r.normgrad, r.history)
end

# ======================================================================================================================
# Main
# ======================================================================================================================
function main()
    BLAS.set_num_threads(1)
    WHICH == "starts" && return make_starts()
    inputs = IN_FAST_ENV ? load_bpeps_tensors(MODEL, BETAS) : load_pepos(MODEL, BETAS)
    starts = haskey(RANDOM_STARTS, WHICH) ? JLD2.load(starts_file(RANDOM_STARTS[WHICH]), "starts") : nothing
    run_one(i, seed, seconds; kwargs...) = (IN_FAST_ENV ? run_fast : run_sander)(inputs[i], starts === nothing ? nothing : starts["$(BETAS[i])/$seed"], seed, seconds; kwargs...)
    key = (RUN, WHICH, chienv, chipeps)

    # Warm-up: one LBFGS iteration, twice. The first time includes the compilation, the second time does not
    first_s, second_s = (@elapsed(run_one(length(BETAS), 1, MAX_SECONDS; optimizer_maxiter = 1)) for _ in 1:2)
    @info "$WHICH: the first call took $(round(first_s; digits = 1)) s, the same call again $(round(second_s; digits = 1)) s; $(memory_note())"

    for seed in SEEDS, (i, β) in enumerate(BETAS)
        t0 = time()
        r = try
            (; run_one(i, seed, MAX_SECONDS)..., check = "ok")
        catch err
            @error "$WHICH β = $β seed $seed failed" exception = (err, catch_backtrace())
            (; f = NaN, m = NaN, f_fresh = NaN, calls = 0, timed_out = false, normgrad = NaN, history = [], check = "ERROR: " * first(sprint(showerror, err), 120))
        end
        time_s = time() - t0
        converged = !r.timed_out && r.normgrad <= (WHICH in ("sander", "lander", "lander_bp") ? OLD_KWARGS.optimizer_tol : STALL_GRADIENT)
        println("RUN $WHICH ($chienv, $chipeps) β = $β seed $seed: m = $(r.m), f = $(r.f), fresh f = $(r.f_fresh), $(r.calls) calls, $(round(time_s; digits = 1)) s, timed out = $(r.timed_out), $(r.check)")
        store("results.csv", "run,version,chi_env,chi_peps,beta,seed,m,f,f_fresh,calls,converged,normgrad,timed_out,time_s,compile_s,cores,check",
              [(key..., β, seed, r.m, r.f, r.f_fresh, r.calls, converged, r.normgrad, r.timed_out, time_s, first_s - second_s, CORES, r.check)])
        store("results_traces.csv", "run,version,chi_env,chi_peps,beta,seed,time_s,f", [(key..., β, seed, t, f) for (t, f) in r.history])
        GC.gc()
        flush(stdout)
    end
    return nothing
end

main()
