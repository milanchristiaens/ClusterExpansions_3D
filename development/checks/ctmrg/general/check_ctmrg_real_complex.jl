# The PEPO of bh_a and xy_h1.5 exists in three versions: complex with cube symmetry, its real part (real, cube symmetry; the traced O is real up to the truncation) and real without cube symmetry.
# All of them describe the same ρ(β), so every algorithm has to give the same observables. We check this and measure which version is the fastest. For D_CE > 3 the traced O is complex, so then there is no real part.
# CTMRG3DOctant needs the cube symmetry, so it cannot use the last version. :svd runs without and with class projectors: on the complex PEPO only the class projectors fit onto each other.

using TensorKit
using TensorKitTensors
using MPSKit
using PEPSKit
using ClusterExpansions
using LinearAlgebra
using JLD2
using Printf
using Dates
const CE = ClusterExpansions

include(joinpath(@__DIR__, "..", "..", "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "initial_pepos", "pepos.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "tools", "run_tools.jl"))

# ======================================================================================================================
# Settings (a Hortense job may pass CE_CHECK_MODEL, CE_CHECK_DIMS (sets chienv_chipeps separated by +), CE_CHECK_BETAS (separated by _) and CE_CHECK_CORES)
# ======================================================================================================================
const MODEL = get(ENV, "CE_CHECK_MODEL", "xy_h1.5_D3")
const M = model_settings(MODEL)
has_complex_pepo(M) || error("$MODEL has a real PEPO: this check is for bh_a and xy_h1.5")
const DIMS = [Tuple(parse.(Int, split(d, '_'))) for d in split(get(ENV, "CE_CHECK_DIMS", "6_3+8_4"), '+')]
const DEFAULT_BETAS = Dict("bh_a" => [0.25, 0.26, 0.40], "xy_h1.5" => [1.12, 1.25, 1.7])
const BETAS = env_override("CE_CHECK_BETAS", parse_betas, DEFAULT_BETAS[M.name])
const CORES = env_override("CE_CHECK_CORES", s -> parse(Int, s), Threads.nthreads())
const MINITER, MAXITER, TOL = 3, 300, 1.0e-6
const RAM_GIB = 3.0
const OUT_CSV = joinpath(model_data_dir("checks/ctmrg/check_ctmrg_real_complex", M.name), "results.csv")
const VERSIONS = M.D_CE > 3 ? [:complex, :nosym] : [:complex, :real, :nosym]
const ALGORITHMS = [
    "bp" => (VERSIONS, nothing),
    "svd_P05" => (VERSIONS, (; projectors = :svd)),
    "svdclass_P05" => (VERSIONS, (; projectors = :svd, class_projectors = true)),
    "octantleadweighted" => (filter(!=(:nosym), VERSIONS), (; ctm_alg = CTMRG3DOctant, face_projector = :lead_weighted)),
    "octantgeneral" => (VERSIONS, (; ctm_alg = CTMRG3DOctantGeneral)),
]
# ======================================================================================================================

# the observables and the times of one contraction
function contract(PEPO, alg, dims; maxiter = MAXITER)
    obss = model_observables(M)
    if alg === nothing
        t = @elapsed (vals, _, ϵs) = bp_expectation_value(PEPO, obss; init = model_init(M), maxiter = 50_000, tol = 1.0e-12, return_messages = true)
        return (; vals, iterations = length(ϵs), converged = ϵs[end] < 1.0e-12, eps_last = ϵs[end], time_ctmrg_s = t, time_contract_s = 0.0)
    end
    chienv, chipeps = dims
    t = @elapsed (_, env, ϵs) = MPSKit.expectation_value(PEPO, [], ℂ^chipeps, ℂ^chienv; alg..., init = ctmrg_init(M), miniter = MINITER, maxiter, tol = TOL, ram_gib = RAM_GIB, return_env = true)
    t2 = @elapsed begin
        @tensor O[-1 -2 -3 -4 -5 -6] := twist(PEPO, 2)[1 1; -1 -2 -3 -4 -5 -6]
        den = CE.contract_onesite_dispatch(env, flip(permute(O, ((), (1, 2, 3, 4, 5, 6))), [4 5 6]), RAM_GIB; plans = nothing)
        vals = map(obss) do obs
            @tensor Mo[-1 -2 -3 -4 -5 -6] := twist(PEPO, 2)[1 2; -1 -2 -3 -4 -5 -6] * obs[2; 1]
            CE.contract_onesite_dispatch(env, flip(permute(Mo, ((), (1, 2, 3, 4, 5, 6))), [4 5 6]), RAM_GIB; plans = nothing) / den
        end
    end
    return (; vals, iterations = length(ϵs), converged = ϵs[end] < TOL, eps_last = ϵs[end], time_ctmrg_s = t, time_contract_s = t2)
end

function main()
    BLAS.set_num_threads(CORES)
    run = Dates.format(now(), "yyyymmdd_HHMM")
    names = model_observable_names(M)
    Os = Dict(v => load_pepos(MODEL, BETAS; version = v) for v in VERSIONS)
    println("$MODEL, PEPO $(pepo_name(M)): imaginary part of the traced O at most ", @sprintf("%.1e", maximum(traced_imag, Os[:complex])))
    # compilation at small dimensions, not measured
    for (_, (versions, alg)) in ALGORITHMS, v in versions
        contract(Os[v][1], alg, (4, 2); maxiter = 4)
    end
    for dims in DIMS, (i, β) in enumerate(BETAS), (name, (versions, alg)) in ALGORITHMS
        alg === nothing && dims != DIMS[1] && continue
        println("\n$name", alg === nothing ? "" : ", (χenv, χpeps) = $dims", ", β = $β")
        first_values = nothing
        for v in versions
            r = try
                contract(Os[v][i], alg, dims)
            catch err
                @error "$name $v β = $β failed" exception = (err, catch_backtrace())
                continue
            end
            order, second = order_parameter(M, real.(r.vals)...), real(r.vals[1])
            first_values === nothing && (first_values = (order, second))
            @printf("  %-8s order parameter %.7f (%+.1e), %s %.7f (%+.1e), %d iterations, %s, %.2f s (%.2e s per iteration), observables %.2f s\n", v, order, order - first_values[1], names[1], second,
                    second - first_values[2], r.iterations, r.converged ? "converged" : "not converged", r.time_ctmrg_s, r.time_ctmrg_s / r.iterations, r.time_contract_s)
            line = results_line(; algorithm = alg === nothing ? "BP" : "CTMRG3D", run, case = "$(name)_$v", pepo = pepo_name(M), M.D_CE, chi_peps = alg === nothing ? 0 : dims[2],
                          chi_env = alg === nothing ? 0 : dims[1], beta = β, obs1_name = names[1], obs1 = real(r.vals[1]), obs2_name = names[2], obs2 = real(r.vals[2]), r.iterations, r.converged,
                          r.eps_last, timed_out = false, time_s = r.time_ctmrg_s + r.time_contract_s, r.time_ctmrg_s, r.time_contract_s, cores = CORES, check = r.converged ? "ok" : "not converged")
            put_rows(OUT_CSV, RESULTS_HEADER, [line]; key = ("case", "pepo", "D_CE", "chi_peps", "chi_env", "beta"))
            flush(stdout)
            GC.gc()
        end
    end
    return nothing
end

main()
