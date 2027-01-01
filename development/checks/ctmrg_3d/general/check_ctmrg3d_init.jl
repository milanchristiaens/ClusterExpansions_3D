# Check of the start of CTMRG3D: the cold starts init = :bp (the cube of O closed with the BP messages, the default), :ones, :random and :nishino_okunishi (several seeds each) and the warm start from a slightly lower β,
# on the exact PEPO of the classical Ising model. At P = 0 the corner spectrum settles long before the order parameter, so we contract m after every MEASURE iterations and count the iterations until |m| has its
# final value. For every set in DIMS, every β in BETAS and every kind of projectors the results go to data/checks/check_ctmrg3d_init/tfim_g0/<date>_<time>.csv.

using TensorKit
using TensorKitTensors
using MPSKit
using PEPSKit
using ClusterExpansions
using LinearAlgebra
using Random
using JLD2
const CE = ClusterExpansions

include(joinpath(@__DIR__, "..", "..", "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "initial_pepos", "pepos.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
const DIMS = [(8, 3, 2), (8, 4, 2)]      # (χenv, χpeps, D_CE); D_CE = 2 is the exact PEPO, which needs no PEPO file
const BETAS = [0.21, 0.215, 0.22, 0.225, 0.23, 0.24, 0.25, 0.30]     # above the transition of BP (0.2027), where all these methods order
const WARM_STEP = 0.005                  # the warm start at β is the converged environment of β - WARM_STEP (which has the BP start)
# the settings of run_ctmrg.jl: the original projectors, and :oblique with class projectors (P = 0)
const PROJECTORS = ["svd" => (; projectors = :svd, west_updates = 1), "obliqueclass" => (; projectors = :oblique, class_projectors = true, west_updates = :auto)]
const SEEDS = [1, 2, 3]                  # init_seed of the random starts
const BLAS_THREADS = 4                   # CTMRG3D gets its parallelism from BLAS (as run_ctmrg.jl)

# CTMRG3D settings
const MEASURE = 5                        # m after every MEASURE iterations
const MAXITER = 300
const CTM_TOL = 1e-7                     # only for west_updates = :auto
const SETTLED = 4                        # we stop when |m| changed by less than TOL_STOP over SETTLED measurements
const TOL_STOP = 1e-6
const TOL_M = 1e-4                       # the iterations that we count: until |m| stays within TOL_M of its final value
const MIN_M = 1e-3                       # a smaller |m| is a start that did not order yet
const MAX_SECONDS = 900.0                # time limit of one run (s)
const RAM_GIB = 3                        # RAM budget of the sliced contraction (contract_onesite_auto); nothing = unsliced contract_onesite
const MACHINE = get(ENV, "CE_CHECK_MACHINE", "laptop")   # contract_onesite_auto uses the plan times of this machine
# false: contract_onesite_auto slices the current tree itself (plans = nothing)
const USE_PLANS = get(ENV, "CE_CHECK_PLANS", "true") == "true"
const ONESITE_KWARGS = USE_PLANS ? (; machine = MACHINE) : (; machine = MACHINE, plans = nothing)

const RANK_TOL = 1e-12                   # a corner singular value (relative to the largest) above this counts for the rank
const NSPEC = 4                          # number of corner singular values written into the CSV

model_of(D_CE) = "tfim_g0_D$D_CE"     # D_CE = 2: the exact PEPO
const T = Float64
const spin_symmetry = Trivial

# ======================================================================================================================
# One run
# ======================================================================================================================
# The corner spectrum of C[1] (corner_spectrum of src/ctmrg3D/ctmrg3D_helpers.jl), sorted and divided by the largest value
function corner_values(env)
    s = sort(abs.(diag(convert(Array, CE.corner_spectrum(env)))); rev = true)
    return s ./ s[1]
end

# init = :warm: from the environment env0 of β - WARM_STEP
function run_one(PEPO, obs, dims, kw, init, seed, env0)
    chienv, chipeps, _ = dims
    t0, env, ms, ϵ, status = time(), env0, Float64[], NaN, "not converged"
    while length(ms) * MEASURE < MAXITER
        # miniter = maxiter: exactly MEASURE iterations, from env (the first time from the start init)
        expvals, env, ϵs, = MPSKit.expectation_value(PEPO, [obs], ℂ^chipeps, ℂ^chienv; kw..., miniter = MEASURE, maxiter = MEASURE, tol = CTM_TOL, verbosity = 0, init = init === :warm ? :bp : init, init_seed = seed,
                                                     env0 = env, return_env = true, ram_gib = RAM_GIB, onesite_kwargs = ONESITE_KWARGS)
        push!(ms, abs(real(expvals[1])))
        ϵ = ϵs[end]
        if length(ms) > SETTLED && ms[end] > MIN_M && maximum(abs.(ms[end-SETTLED:end] .- ms[end])) < TOL_STOP
            status = "converged"
            break
        end
        time() - t0 > MAX_SECONDS && (status = "timed out"; break)
    end
    last_far = findlast(m -> abs(m - ms[end]) > TOL_M, ms)
    s = corner_values(env)
    return (; m = ms[end], iters = MEASURE * (something(last_far, 0) + 1), eps = ϵ, status, time_s = time() - t0, rank = count(>(RANK_TOL), s),
            spec = [i <= length(s) ? s[i] : 0.0 for i in 1:NSPEC], env)
end

# ======================================================================================================================
# CSV
# ======================================================================================================================
const HEADER = "chi_env,chi_peps,D_CE,beta,projectors,init,seed,m,iterations,eps_last,status,time_s,rank," * join(("s$i" for i in 1:NSPEC), ",")

function append_row(path, dims, β, projectors, init, seed, r)
    open(path, "a") do io
        println(io, join((dims..., β, projectors, init, seed, r.m, r.iters, r.eps, r.status, round(r.time_s; digits = 2), r.rank, r.spec...), ","))
    end
    return nothing
end

# ======================================================================================================================
# Main
# ======================================================================================================================
function main()
    BLAS.set_num_threads(BLAS_THREADS)
    outdir = normpath(joinpath(@__DIR__, "..", "..", "..", "..", "data", "checks", "check_ctmrg3d_init", "tfim_g0"))
    mkpath(outdir)
    path = joinpath(outdir, Libc.strftime("%Y%m%d_%H%M", time()) * ".csv")
    write(path, HEADER * "\n")
    @info "Results: $path (threads = $(Threads.nthreads()), BLAS threads = $(BLAS.get_num_threads()))"
    obs = SpinOperators.σᶻ(T, spin_symmetry)

    # Warm-up (compilation, not stored): the smallest β, the first set, both kinds of projectors, a few iterations
    let PEPO = only(load_pepos(model_of(DIMS[1][3]), [BETAS[1]])), t0 = time()
        for (_, kw) in PROJECTORS
            MPSKit.expectation_value(PEPO, [obs], ℂ^DIMS[1][2], ℂ^DIMS[1][1]; kw..., miniter = 1, maxiter = 2, init = :random,
                                     return_env = true, ram_gib = RAM_GIB, onesite_kwargs = ONESITE_KWARGS)
        end
        @info "Warm-up took $(round(time() - t0; digits = 1)) s"
    end

    for dims in DIMS
        PEPOs = load_pepos(model_of(dims[3]), BETAS)
        PEPOs_warm = load_pepos(model_of(dims[3]), BETAS .- WARM_STEP)
        for (i, β) in enumerate(BETAS), (projectors, kw) in PROJECTORS, (init, seed) in [(:bp, 0); (:warm, 0); (:ones, 0); [(:random, s) for s in SEEDS]; [(:nishino_okunishi, s) for s in SEEDS]]
            r = try
                env0 = init === :warm ? run_one(PEPOs_warm[i], obs, dims, kw, :bp, 1, nothing).env : nothing
                run_one(PEPOs[i], obs, dims, kw, init, max(seed, 1), env0)
            catch err
                @error "$dims β = $β $projectors $init seed $seed failed" exception = (err, catch_backtrace())
                (; m = NaN, iters = 0, eps = NaN, status = "ERROR: " * first(sprint(showerror, err), 100), time_s = NaN, rank = 0, spec = fill(NaN, NSPEC), env = nothing)
            end
            r = Base.structdiff(r, NamedTuple{(:env,)})
            append_row(path, dims, β, projectors, init, seed, r)
            println("RUN $dims β = $β $projectors $init", seed == 0 ? "" : " seed $seed", ": m = $(r.m), $(r.iters) it, ϵ = $(r.eps), $(r.status), ",
                    "$(round(r.time_s; digits = 1)) s, corner rank $(r.rank), spectrum $(round.(r.spec; sigdigits = 3))")
            flush(stdout)
        end
    end
    return nothing
end

main()
