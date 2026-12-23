# Does CTMRG3D :svd give the belief propagation (BP) answer also for the transverse-field Ising model at g ≠ 0 and for the Bose-Hubbard model, and do the octant
# variants do better? For one model of model_pepos.jl we run BP and the cases below at its β list (cold start at every β) and append both observables per β
# to data/profiling/comparing/models_3D_CE_results.csv.

using TensorKit
using TensorKitTensors
using MPSKit
using PEPSKit
using ClusterExpansions
using LinearAlgebra
using Printf
using JLD2
using TimerOutputs
const CE = ClusterExpansions
const to = CE.to

include(joinpath(@__DIR__, "..", "tools", "timing_io.jl"))
include(joinpath(@__DIR__, "..", "tools", "compare_tools.jl"))
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "pepo_files.jl"))
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "model_pepos.jl"))

# ======================================================================================================================
# Settings (a Hortense job passes CE_MODEL, CE_COMPARE_DIMS, CE_COMPARE_CASES, CE_COMPARE_RUN, CE_COMPARE_BETAS, CE_COMPARE_MAXITER, CE_COMPARE_BUDGET_S, CE_COMPARE_CORES, CE_COMPARE_RAM, CE_COMPARE_INIT, CE_COMPARE_INIT_SEED, CE_COMPARE_TRACE)
# ======================================================================================================================
const MODEL = get(ENV, "CE_MODEL", "tfim_g2")
const M = model_settings(MODEL)
const ROW_MODEL = model_row_name(MODEL)
const chienv, chipeps, D_CE = compare_dims((8, 4, M.D_CE))
D_CE == M.D_CE || error("D_CE = $D_CE of the dims is not the D_CE $(M.D_CE) of the model $MODEL")
const β_obs = env_override("CE_COMPARE_BETAS", s -> job_betas(M, s), M.betas)   # "high", "octvb" or a list (job_betas in model_pepos.jl)
const CORES = parse(Int, get(ENV, "CE_COMPARE_CORES", "4"))
const RUN_BUDGET_S = env_override("CE_COMPARE_BUDGET_S", s -> parse(Float64, s), 64 * 3600.0 / CORES)   # 64 core hours per case
const MAX_OBS_FACTOR = 2.0        # one β gets at most this times its equal share of the budget (near βc we need more time than elsewhere)
const MAX_SECONDS_OBS = MAX_OBS_FACTOR * RUN_BUDGET_S / length(β_obs)
const MIN_SECONDS_OBS = 60.0
const MAXITER = env_override("CE_COMPARE_MAXITER", s -> parse(Int, s), 300)
const MINITER = 3
const TOL = 1e-7
const OCTANT_TOL = 1e-6          # the octant cases level off at ϵ ≈ 1e-7 – 1e-6, where m has settled
const INIT = env_override("CE_COMPARE_INIT", Symbol, :bp)   # cold start: bp (the cube of O tensors closed with the BP messages), random, ones or nishino_okunishi
const TRACE = env_override("CE_COMPARE_TRACE", s -> parse(Int, s), 0)   # > 0: also the observables after every TRACE iterations (a line TRACE in the log)
const INIT_SEED = env_override("CE_COMPARE_INIT_SEED", s -> parse(Int, s), 1)   # seed of the random cold start (CTMRG3D and BP)
const WARM_START = false          # false: cold start at every β (a warm start from a symmetric state stays symmetric between the BP βc and the true βc)
const WARM_WINDOW = 0.02          # with WARM_START: cold start when |β - beta_c of the model| < WARM_WINDOW
const STAGNATION_WINDOW = 20      # stagnation stop of the :svd P = 0 cases (they may not converge)
const RAM_GIB = env_override("CE_COMPARE_RAM", s -> parse(Float64, s), 5.0)   # RAM budget (GiB) of the sliced contraction: TREE_CURRENT with the fewest cuts
const BP_TOL = 1e-12
const BP_MAXITER = 50_000
# (name, ctm_alg kwargs); bp is computed for every β of every job (cheap)
const CASES_ALL = [
    ("svd_P05", (; ctm_alg = CTMRG3D, projectors = :svd, projector_exponent = 0.5, class_projectors = false)),
    ("svd_P0", (; ctm_alg = CTMRG3D, projectors = :svd, projector_exponent = 0.0, class_projectors = false, stagnation_window = STAGNATION_WINDOW)),
    ("svdclass_P0", (; ctm_alg = CTMRG3D, projectors = :svd, projector_exponent = 0.0, class_projectors = true, stagnation_window = STAGNATION_WINDOW)),
    # P = 0 from the random start, without the stagnation stop (m settles, ϵ does not)
    ("svd_P0long", (; ctm_alg = CTMRG3D, projectors = :svd, projector_exponent = 0.0, init = :random)),
    # the exponent P of the projectors U·S^P between 0 and 1/2
    ("svd_P010", (; ctm_alg = CTMRG3D, projectors = :svd, projector_exponent = 0.10)),
    ("svd_P015", (; ctm_alg = CTMRG3D, projectors = :svd, projector_exponent = 0.15)),
    ("svd_P020", (; ctm_alg = CTMRG3D, projectors = :svd, projector_exponent = 0.20)),
    ("svd_P030", (; ctm_alg = CTMRG3D, projectors = :svd, projector_exponent = 0.30)),
    ("octantunweighted", (; ctm_alg = CTMRG3DOctant, face_projector = :unweighted)),
    ("octantsigmaweighted", (; ctm_alg = CTMRG3DOctant, face_projector = :sigma_weighted)),
    ("octantleadweighted", (; ctm_alg = CTMRG3DOctant, face_projector = :lead_weighted)),
    # the projectors from the whole cube of eight octants (ctmrg3D_full.jl): both, or only P_c
    ("octantfull", (; ctm_alg = CTMRG3DOctant, corner_projector = :full, face_projector = :full)),
    ("octantfullcorner", (; ctm_alg = CTMRG3DOctant, corner_projector = :full, face_projector = :lead_weighted)),
    # P_f from the fidelity of the half cube, with the exponent Ξ of the lowest free energy (fold_scan)
    ("octantfold", (; ctm_alg = CTMRG3DOctant, face_projector = :fold)),
    # the octant without cube symmetry, on the real PEPO without cube symmetry of bh_a and xy_h1.5 (for the other models on their normal PEPO)
    ("octantgeneral", (; ctm_alg = CTMRG3DOctantGeneral)),
]
case_tol(name) = startswith(name, "octant") ? OCTANT_TOL : TOL
const CASES = filter(c -> c[1] in compare_cases(["svd_P05", "octantleadweighted"], [c[1] for c in CASES_ALL]), CASES_ALL)
# ======================================================================================================================

function O_and_Ms(PEPO, obss)
    @tensor O[-1 -2 -3 -4 -5 -6] := twist(PEPO, 2)[1 1; -1 -2 -3 -4 -5 -6]
    O = flip(permute(O, ((), (1, 2, 3, 4, 5, 6))), [4 5 6])
    Ms = map(obss) do obs
        @tensor Mo[-1 -2 -3 -4 -5 -6] := twist(PEPO, 2)[1 2; -1 -2 -3 -4 -5 -6] * obs[2; 1]
        flip(permute(Mo, ((), (1, 2, 3, 4, 5, 6))), [4 5 6])
    end
    return O, Ms
end

# BP at every β from a random start (a warm start stays in the symmetric fixed point)
function run_bp(Os, obss, names, run)
    for (i, β) in enumerate(β_obs)
        t = @elapsed (vals, _, ϵs) = bp_expectation_value(Os[i], obss; init = model_init(M), init_seed = INIT_SEED, maxiter = BP_MAXITER, tol = BP_TOL, return_messages = true)
        conv = ϵs[end] < BP_TOL
        println("OBS bp β = $β: $(names[1]) = $(real(vals[1])), $(names[2]) = $(real(vals[2])), $(length(ϵs)) iterations, $(conv ? "converged" : "not converged")")
        append_models_row((ROW_MODEL, "BP", run, "bp", β, D_CE, 0, 0, names[1], real(vals[1]), names[2], real(vals[2]), length(ϵs), conv, ϵs[end], false, t, 1, conv ? "ok" : "not converged"))
    end
    return nothing
end

# octantfold: every Ξ gives a line FOLD in the log, the row in the results file is the one with the lowest f; the observables come from the boundary PEPS
const FOLD_EXPONENTS = env_override("CE_COMPARE_FOLD_EXPONENTS", parse_betas, [0.0, 0.15, 0.3, 0.6, 1.0])
# octantfull at the same measure: the full-cube projectors, converged from the same start, with f and the observables from the boundary PEPS; the observables from the contraction of the
# 27 tensors are in the check column (env ...), because that is where these projectors end at the BP value
function full_cube_scan(PEPO, obss; max_seconds)
    env_vals, env, ϵs, timed_out = MPSKit.expectation_value(PEPO, obss, ℂ^chipeps, ℂ^chienv; ctm_alg = CTMRG3DOctant, corner_projector = :full, face_projector = :full, return_env = true,
                                                            max_seconds, miniter = MINITER, maxiter = MAXITER, tol = OCTANT_TOL, init = INIT, init_seed = INIT_SEED)
    f, vals = ClusterExpansions.boundary_free_energy(PEPO, env, obss)
    return [(; Ξ = NaN, f, vals, env, iters = length(ϵs), eps = ϵs[end], timed_out, env_vals)]
end

function run_fold_case(name, Os, obss, names, run)
    label(r) = name == "octantfull" ? "env " * join([round(real(v); digits = 6) for v in r.env_vals], " ") : "Xi $(isnan(r.Ξ) ? "lead" : round(r.Ξ; digits = 4))"
    t_case = time()
    for (i, β) in enumerate(β_obs)
        allowed = obs_seconds_allowed(RUN_BUDGET_S, t_case, length(β_obs) - i + 1; min_s = MIN_SECONDS_OBS, max_s = MAX_SECONDS_OBS)
        t0 = time()
        try
            rs = name == "octantfull" ? full_cube_scan(Os[i], obss; max_seconds = allowed) :
                 fold_scan(Os[i], obss, ℂ^chipeps, ℂ^chienv; exponents = FOLD_EXPONENTS, max_seconds = allowed, miniter = MINITER, maxiter = MAXITER, tol = OCTANT_TOL, init = INIT, init_seed = INIT_SEED)
            for r in rs
                println("$(name == "octantfull" ? "FULL" : "FOLD") β = $β: $(label(r)), f = $(r.f), $(names[1]) = $(r.vals[1]), $(names[2]) = $(r.vals[2]), $(r.iters) iterations, ϵ = $(r.eps)")
            end
            r = rs[1]
            conv = r.eps < OCTANT_TOL
            check = (conv ? "ok" : r.timed_out ? "timed out" : "not converged") * "; $(label(r)); f $(r.f)"
            println("OBS $name β = $β: $(names[1]) = $(r.vals[1]), $(names[2]) = $(r.vals[2]), $(round(time() - t0; digits = 1)) s, $check; ", memory_note())
            append_models_row((ROW_MODEL, "CTMRG3D", run, name, β, D_CE, chipeps, chienv, names[1], r.vals[1], names[2], r.vals[2], r.iters, conv, r.eps, r.timed_out, time() - t0, CORES, check))
        catch err
            @error "OBS $name β = $β failed" exception = (err, catch_backtrace())
            append_models_row((ROW_MODEL, "CTMRG3D", run, name, β, D_CE, chipeps, chienv, names[1], NaN, names[2], NaN, 0, false, NaN, false, time() - t0, CORES,
                        "ERROR: " * first(sprint(showerror, err), 120)))
        end
        GC.gc()
        flush(stdout); flush(stderr)
    end
    return nothing
end

function run_case(name, kw, Os, obss, names, run)
    name in ("octantfold", "octantfull") && return run_fold_case(name, Os, obss, names, run)
    @info "===== $MODEL, case $name, (χenv, χpeps, D_CE) = ($chienv, $chipeps, $D_CE), budget $RUN_BUDGET_S s ====="
    t_case = time()
    env_prev = nothing
    for (i, β) in enumerate(β_obs)
        allowed = obs_seconds_allowed(RUN_BUDGET_S, t_case, length(β_obs) - i + 1; min_s = MIN_SECONDS_OBS, max_s = MAX_SECONDS_OBS)
        warm = WARM_START && env_prev !== nothing && warm_start_at(β, M.beta_c, WARM_WINDOW)
        t0 = time()
        try
            # the environment only (no observable), then O and both M contracted once each
            O, Ms = O_and_Ms(Os[i], obss)
            kwc = (; machine = "hortense", plans = nothing)
            local vals
            env, ϵs, timed_out = warm ? env_prev : nothing, Float64[], false
            while true
                _, env, ϵnew, timed_out = MPSKit.expectation_value(Os[i], [], ℂ^chipeps, ℂ^chienv; return_env = true, env0 = env,
                                                                  miniter = MINITER, maxiter = TRACE > 0 ? min(TRACE, MAXITER - length(ϵs)) : MAXITER, tol = case_tol(name),
                                                                  init = INIT, init_seed = INIT_SEED, max_seconds = max(1.0, allowed - (time() - t0)), ram_gib = RAM_GIB, onesite_kwargs = kwc, kw...)
                append!(ϵs, ϵnew)
                den = CE.contract_onesite_dispatch(env, O, RAM_GIB; kwc...)
                vals = [CE.contract_onesite_dispatch(env, Mo, RAM_GIB; kwc...) / den for Mo in Ms]
                (ϵs[end] < case_tol(name) || timed_out || TRACE == 0 || length(ϵs) >= MAXITER) && break
                println("TRACE $name β = $β: $(length(ϵs)) iterations, ϵ = $(ϵs[end]), $(names[1]) = $(real(vals[1])), $(names[2]) = $(real(vals[2]))")
                flush(stdout)
            end
            conv = ϵs[end] < case_tol(name)
            check = (conv ? "ok" : timed_out ? "timed out" : length(ϵs) < MAXITER ? "stopped (no progress)" : "not converged") * (warm || !WARM_START ? "" : "; cold start")
            dt = time() - t0
            println("OBS $name β = $β: $(names[1]) = $(real(vals[1])), $(names[2]) = $(real(vals[2])), $(length(ϵs)) iterations, ϵ = $(ϵs[end]), ",
                    "$(round(dt; digits = 1)) s, $check; ", memory_note())
            append_models_row((ROW_MODEL, "CTMRG3D", run, name, β, D_CE, chipeps, chienv, names[1], real(vals[1]), names[2], real(vals[2]), length(ϵs), conv, ϵs[end],
                        timed_out, dt, CORES, check))
            env_prev = env
        catch err
            @error "OBS $name β = $β failed" exception = (err, catch_backtrace())
            append_models_row((ROW_MODEL, "CTMRG3D", run, name, β, D_CE, chipeps, chienv, names[1], NaN, names[2], NaN, 0, false, NaN, false, time() - t0, CORES,
                        "ERROR: " * first(sprint(showerror, err), 120)))
        end
        GC.gc()
        flush(stdout); flush(stderr)
    end
    return nothing
end

function main()
    BLAS.set_num_threads(CORES)
    outdir = compare_run_dir(@__FILE__)
    run = basename(outdir)
    open(joinpath(outdir, "settings.txt"), "a") do io
        println(io, "MODEL = $MODEL ($M), dims = ($chienv, $chipeps, $D_CE), β = $β_obs, cases = $([c[1] for c in CASES]), budget $RUN_BUDGET_S s on $CORES cores, ",
                "MAXITER = $MAXITER, TOL = $TOL, OCTANT_TOL = $OCTANT_TOL, INIT = $INIT, WARM_START = $WARM_START, WARM_WINDOW = $WARM_WINDOW, RAM_GIB = $RAM_GIB, INIT = $INIT, TRACE = $TRACE, Julia $(VERSION), host $(gethostname())")
    end
    obss = model_observables(M)
    names = model_observable_names(M)
    Os = load_model_pepos(MODEL, β_obs)
    @info "$MODEL: PEPOs of $(model_pepo_file(MODEL)), run $run, results $MODELS_RESULTS_PATH"
    # warm-up (compilation) at tiny dimensions
    for (_, kw) in CASES
        MPSKit.expectation_value(Os[1], [], ℂ^2, ℂ^4; return_env = true, miniter = 0, maxiter = 1, init = INIT, kw...)
    end
    run_bp(Os, obss, names, run)
    for (name, kw) in CASES
        nosym = name == "octantgeneral" && model_init(M) === :first
        run_case(name, kw, nosym ? load_model_pepos(MODEL, β_obs; nosym) : Os, obss, names, run)
    end
    return nothing
end

main()
