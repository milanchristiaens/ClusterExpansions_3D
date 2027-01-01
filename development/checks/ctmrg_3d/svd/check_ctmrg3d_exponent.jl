# Check of the exponent P of the :svd projectors U·S^P of CTMRG3D (P = 1/2: the original projectors, P = 0: isometries, P = Inf: only the leading singular vector). For one model of models.jl we contract the same PEPOs with BP
# and with every P of EXPONENTS, and store both observables of the model per β in data/checks/check_ctmrg3d_exponent/<model>/results.csv. plot_checks.jl makes the figures.
# The same scan is possible for the :oblique projectors and for both with class projectors (PROJECTORS and CLASS); each has its own results file.

using TensorKit
using TensorKitTensors
using MPSKit
using PEPSKit
using ClusterExpansions
using LinearAlgebra
using Printf
using JLD2
using Dates

include(joinpath(@__DIR__, "..", "..", "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "initial_pepos", "pepos.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "tools", "run_tools.jl"))

# ======================================================================================================================
# Settings (a Hortense job may pass CE_CHECK_MODEL, CE_CHECK_DIMS, CE_CHECK_EXPONENTS, CE_CHECK_BETAS, CE_CHECK_BUDGET_S, CE_CHECK_CORES, CE_CHECK_RUN, CE_CHECK_PROJECTORS and CE_CHECK_CLASS)
# ======================================================================================================================
const MODEL = get(ENV, "CE_CHECK_MODEL", "tfim_g0")
const M = model_settings(MODEL)
const chienv, chipeps = parse.(Int, split(get(ENV, "CE_CHECK_DIMS", "12_4"), '_'))
const EXPONENTS = parse.(Float64, split(get(ENV, "CE_CHECK_EXPONENTS", "0.0_0.05_0.1_0.15_0.2_0.3_0.5_1.0_Inf"), '_'))
# the β of the model; for tfim_g0 also β below the transition, from below the transition of BP (β = 0.2027) on. Its PEPO is exact, so it needs no PEPO file and any β is possible
const LOW_BETAS_G0 = [0.20, 0.2025, 0.205, 0.2075, 0.2125, 0.215, 0.2175]
const BETAS = haskey(ENV, "CE_CHECK_BETAS") ? job_betas(M, ENV["CE_CHECK_BETAS"]) : M.exact ? sort(vcat(LOW_BETAS_G0, compare_betas(M))) : compare_betas(M)
const PROJECTORS = Symbol(get(ENV, "CE_CHECK_PROJECTORS", "svd"))              # :svd or :oblique
const CLASS = get(ENV, "CE_CHECK_CLASS", "false") == "true"
const CORES = parse(Int, get(ENV, "CE_CHECK_CORES", "4"))
const BUDGET_S = parse(Float64, get(ENV, "CE_CHECK_BUDGET_S", "10800"))     # time limit per P (s); one β gets at most twice its equal share
const RUN = get(ENV, "CE_CHECK_RUN", Dates.format(now(), "yyyymmdd_HHMM"))
# P = 0 starts from a random environment (from the BP start its m does not settle), the other P from the BP start
start(P) = P == 0 ? :random : ctmrg_init(M)
# P = Inf: S^P divided by its largest value keeps one singular vector per bond, so we use bond dimensions 1 with P = 0
settings(P) = isinf(P) ? (; Vbp = ℂ^1, Vv = ℂ^1, exponent = 0.0) : (; Vbp = ℂ^chipeps, Vv = ℂ^chienv, exponent = P)
# for P ≥ 1 the corner becomes rank one and its spectrum no longer changes, so the stopping rule does not see the convergence: we do at least 200 iterations
miniter(P) = P >= 1 ? 200 : 3
const MAXITER = 400
const TOL = 1.0e-7
const RAM_GIB = 5.0               # RAM budget (GiB) of the sliced contraction of the observables
const BP_TOL = 1.0e-12
const BP_MAXITER = 50_000
const OUT_CSV = joinpath(model_data_dir("checks/check_ctmrg3d_exponent", M.name), "results" * (PROJECTORS === :svd && !CLASS ? "" : "_$PROJECTORS") * (CLASS ? "_class" : "") * ".csv")
# ======================================================================================================================

# one row of the results file; P = "BP" for the BP value
function record(β, P, vals, iterations, eps_last, converged, time_s, check)
    row = (; run = RUN, model = M.name, pepo = pepo_name(M), D_CE = M.D_CE, chi_env = P == "BP" ? 0 : chienv, chi_peps = P == "BP" ? 0 : chipeps, beta = β, P, obs1 = vals[1], obs2 = vals[2],
             iterations, eps_last, converged, time_s = round(time_s; digits = 1), cores = CORES, check = replace(check, ',' => ';', '\n' => ' '))
    with_results_lock(OUT_CSV) do
        isfile(OUT_CSV) || open(io -> println(io, join(keys(row), ",")), OUT_CSV, "w")
        open(io -> println(io, join(values(row), ",")), OUT_CSV, "a")
    end
    @printf("%s β %.4f P %-4s: %.6f %.6f, %d iterations, ϵ %.1e, %.1f s, %s\n", MODEL, β, P, vals[1], vals[2], iterations, eps_last, time_s, check)
    flush(stdout)
    return nothing
end

function run_bp(PEPOs, obss)
    for (β, PEPO) in zip(BETAS, PEPOs)
        t = @elapsed (vals, _, ϵs) = bp_expectation_value(PEPO, obss; init = model_init(M), init_seed = 1, maxiter = BP_MAXITER, tol = BP_TOL, return_messages = true)
        conv = ϵs[end] < BP_TOL
        record(β, "BP", real.(vals), length(ϵs), ϵs[end], conv, t, conv ? "ok" : "not converged")
    end
    return nothing
end

function run_exponent(P, PEPOs, obss)
    t_start = time()
    s = settings(P)
    for (i, β) in enumerate(BETAS)
        max_seconds = obs_seconds_allowed(BUDGET_S, t_start, length(BETAS) - i + 1; min_s = 60.0, max_s = 2 * BUDGET_S / length(BETAS))
        t0 = time()
        try
            vals, _, ϵs, timed_out = MPSKit.expectation_value(PEPOs[i], obss, s.Vbp, s.Vv; return_env = true, projectors = PROJECTORS, class_projectors = CLASS, projector_exponent = s.exponent, init = start(P), init_seed = 1,
                                                              miniter = miniter(P), maxiter = MAXITER, tol = TOL, max_seconds, ram_gib = RAM_GIB, onesite_kwargs = (; machine = "hortense", plans = nothing))
            conv = ϵs[end] < TOL
            record(β, P, real.(vals), length(ϵs), ϵs[end], conv, time() - t0, conv ? "ok" : timed_out ? "timed out" : "not converged")
        catch err
            @error "$MODEL β = $β, P = $P failed" exception = (err, catch_backtrace())
            record(β, P, (NaN, NaN), 0, NaN, false, time() - t0, "ERROR: " * first(sprint(showerror, err), 100))
        end
        GC.gc()
    end
    return nothing
end

function main()
    BLAS.set_num_threads(CORES)
    mkpath(dirname(OUT_CSV))
    @info "$MODEL, :$PROJECTORS$(CLASS ? " class" : "") projectors, (χenv, χpeps, D_CE) = ($chienv, $chipeps, $(M.D_CE)), P = $EXPONENTS, β = $BETAS, run $RUN, results $OUT_CSV"
    PEPOs = load_pepos(MODEL, BETAS)
    obss = model_observables(M)
    run_bp(PEPOs, obss)
    foreach(P -> run_exponent(P, PEPOs, obss), EXPONENTS)
    return nothing
end

main()
