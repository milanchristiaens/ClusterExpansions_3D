# At a point where the fresh-f check of vbPEPS failed although the optimization converged (tfim_g4.5, β 0.55), we redo the optimization of the model
# comparison for each start and then compute f and the observables of the final ψ with other environments: the carried one continued, and new ones
# grown from a product state, for several χenv, dense or block-Krylov, with a strict CTMRG. This shows which f is right and where the two fixed points come from.

using TensorKit
using TimerOutputs
using Random
using LinearAlgebra
using JLD2
using Printf

basename(dirname(Base.active_project())) == "fast_vbpeps" ||
    error("Run this check in the BetterPEPSKit environment: julia -t 4 --project=development/fast_vbpeps development/checks/vbpeps/check_vbpeps_fresh_env.jl")
include(joinpath(@__DIR__, "..", "..", "fast_vbpeps", "fast_bpeps.jl"))           # module FastBpeps
using BetterPEPSKit
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "pepo_files.jl"))
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "model_pepos.jl"))         # load_model_bpeps_tensors

# ======================================================================================================================
# Settings (a Hortense job may pass CE_CHECK_MODEL, CE_CHECK_BETA)
# ======================================================================================================================
const MODEL = get(ENV, "CE_CHECK_MODEL", "tfim_g4.5")
const BETA = parse(Float64, get(ENV, "CE_CHECK_BETA", "0.55"))
const CHIENV, CHIPEPS = 18, 5                 # the dims of the model comparison (D_CE of the model)
const STARTS = [0, 1]                          # power steps of the start states (START_STEPS of pepo_files.jl)
const MAX_SECONDS = 3000.0                     # time limit of one optimization (s)
const SEED = 1000
# the optimization, as models_3D_CE_vbpeps_compare.jl with boundary maxiter 100
const RUN_KW = (; boundary_c4v = true, symmetric = true, sparse = true, truncation_window = 4, truncation_rtol = 1.0e-3, boundary_tol = 1.0e-8,
                boundary_maxiter = 100, boundary_verbosity = 0, gradient_tol = 1.0e-6, gradient_maxiter = 20, gradient_krylovdim = 30,
                optimizer_memory = 64, optimizer_tol = 1.0e-5, optimizer_maxiter = 500, optimizer_verbosity = 1, differentiate_environment = false)
# the environments we evaluate the final ψ with: (start, χenv, sparse); :carried only at CHIENV
const EVALS = [(:carried, CHIENV, true), (:carried, CHIENV, false),
               [(:fresh, χ, sp) for χ in (CHIENV, 24, 32) for sp in (true, false)]...]
const EVAL_TOL, EVAL_MAXITER = 1.0e-10, 1000   # a strict CTMRG for the evaluations
const OUT_FILE = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "checks", "vbpeps", "fresh_env.csv"))
# ======================================================================================================================

convergence(info) = hasproperty(info, :convergence_error) ? info.convergence_error : NaN

# f and the observables of psi with environments grown from env2/env3 (carried) or from a product state (fresh)
function evaluate(O, Ms, psi, env2, env3, start, χ, sparse)
    alg = FastBpeps.bpeps_boundary_alg(χ; boundary_c4v = true, sparse, truncation_window = 4, truncation_rtol = 1.0e-3, boundary_tol = EVAL_TOL,
                                       boundary_maxiter = EVAL_MAXITER)
    n2, n3 = InfiniteSquareNetwork(psi), InfiniteSquareNetwork(psi, InfinitePEPO(O))
    e2 = start === :carried ? env2 : FastBpeps.bpeps_initial_environment(alg, n2, χ; window = 4)
    e3 = start === :carried ? env3 : FastBpeps.bpeps_initial_environment(alg, n3, χ; window = 4)
    e2, info2 = leading_boundary(e2, n2, deepcopy(alg))
    e3, info3 = leading_boundary(e3, n3, deepcopy(alg))
    f = -log(abs(network_value(n3, e3) / network_value(n2, e2)))
    ms = real.(FastBpeps.bpeps_observables(O, Ms, (; psi, env3 = e3)))
    return (; f, ms, conv2 = convergence(info2), conv3 = convergence(info3))
end

function main()
    BLAS.set_num_threads(1)
    m = model_settings(MODEL)
    inp = only(load_model_bpeps_tensors(MODEL, [BETA], CHIPEPS))
    O = FastBpeps.unpack_tensor(inp.O)
    Ms = map(FastBpeps.unpack_tensor, inp.M)
    names = model_observable_names(m)
    mkpath(dirname(OUT_FILE))
    isfile(OUT_FILE) || open(io -> println(io, "model,beta,start,f_run,f_fresh_check,normgrad,timed_out,env,chi_env,sparse,f,",
                                          "$(names[1]),$(names[2]),conv_err2,conv_err3,time_s"), OUT_FILE, "w")
    # compilation with tiny settings
    FastBpeps.run_observation("warmup", inp.O, inp.M, inp.starts[1], CHIPEPS, CHIENV; warm = false, seed = SEED,
                              RUN_KW..., optimizer_maxiter = 1, boundary_maxiter = 20)
    for k in STARTS
        key = "k$k"
        @info "===== $MODEL β = $BETA, start $key, (χenv, χpeps) = ($CHIENV, $CHIPEPS) ====="
        res = FastBpeps.run_observation(key, inp.O, inp.M, inp.starts[findfirst(==(k), START_STEPS)], CHIPEPS, CHIENV; warm = false, seed = SEED,
                                        fresh_check = true, max_seconds = MAX_SECONDS, RUN_KW...)
        psi, env2, env3 = FastBpeps.STATES[key]
        @printf("RUN %s: f %.10f  f_fresh_check %.10f  Δf %.2e  gradient %.2e  timed out %s  %s = %.6f  %s = %.6f\n", key, res.cost, res.f_fresh,
                abs(res.f_fresh - res.cost), res.normgrad, res.timed_out, names[1], real(res.m[1]), names[2], real(res.m[2]))
        for (start, χ, sp) in EVALS
            t = @elapsed r = try
                evaluate(O, Ms, psi, env2, env3, start, χ, sp)
            catch err
                @error "evaluation $start χ $χ sparse $sp failed" exception = (err, catch_backtrace())
                (; f = NaN, ms = [NaN, NaN], conv2 = NaN, conv3 = NaN)
            end
            @printf("ENV %s %-8s χ %2d %-6s: f %.10f (f - f_run %+.2e)  %s = %.6f  %s = %.6f  ϵ %.1e / %.1e  (%.0f s)\n", key, start, χ,
                    sp ? "sparse" : "dense", r.f, r.f - res.cost, names[1], r.ms[1], names[2], r.ms[2], r.conv2, r.conv3, t)
            open(OUT_FILE, "a") do io
                println(io, join((MODEL, BETA, key, res.cost, res.f_fresh, res.normgrad, res.timed_out, start, χ, sp, r.f, r.ms[1], r.ms[2],
                                  r.conv2, r.conv3, round(t; digits = 1)), ","))
            end
            flush(stdout)
        end
    end
    return nothing
end

main()
