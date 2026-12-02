# Checks how well the CE PEPO of the transverse-field Ising model holds up at high β (error source 2, the truncation to D_CE): BP observables of PEPOs
# built in different ways at the same β. BP is the same contraction for all of them, so differences come from the PEPO only.
# Ways: evolved at D_CE = D for every D in DS; evolved at D_HIGH and truncated to D_LOW once at the end; doubling at D_LOW (ρ(2β) = ρ(β)ρ(β), few truncations).

using TensorKit
using TensorKitTensors
using MPSKit
using PEPSKit
using ClusterExpansions
using LinearAlgebra
using JLD2
using Random
using Printf

include(joinpath(@__DIR__, "..", "..", "initial_pepos", "pepo_files.jl"))
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "model_pepos.jl"))

# ======================================================================================================================
# Settings (a Hortense job may pass CE_CHECK_POINTS as g:β separated by +, and CE_CHECK_DS, CE_CHECK_D_HIGH, CE_CHECK_D_LOW)
# ======================================================================================================================
const POINTS = [Tuple(parse.(Float64, split(p, ':'))) for p in split(get(ENV, "CE_CHECK_POINTS", "3.5:0.55+4.5:0.75"), '+')]
const DS = parse.(Int, split(get(ENV, "CE_CHECK_DS", "3_4_5"), '_'))
const D_HIGH = parse(Int, get(ENV, "CE_CHECK_D_HIGH", "5"))
const D_LOW = parse(Int, get(ENV, "CE_CHECK_D_LOW", "3"))
const DBETA = 0.005
const OUT_CSV = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "checks", "pepo_high_beta", "results.csv"))
# ======================================================================================================================

model(g, D) = (; kind = :ising, J = 1.0, g, D_CE = D, dbeta = DBETA, betas = Float64[], betas_high = Float64[])
trunc(D) = NoEnvTruncation(truncrank(D))

# ρ(β) evolved in steps of DBETA at bond dimension D (the way of build_model_pepos)
evolve(g, β, D) = only(build_model_pepos(merge(model(g, D), (; betas = [β]))))

# truncate a PEPO once to bond dimension D (product with the PEPO of β = 0)
function truncate_to(O, g, D)
    I = ClusterExpansions.evolution_operator_cubic(model_ce(model(g, D)), 0.0; T_conv = Float64)
    return first(approximate_state((O, I), trunc(D); rot_invariance = true))
end

# ρ(n DBETA) from ρ(DBETA) by squaring (binary expansion of n): about 2 log2(n) truncations instead of n
function doubling(g, β, D)
    n = round(Int, β / DBETA)
    A = evolve(g, DBETA, D)
    R = nothing
    while n > 0
        isodd(n) && (R = R === nothing ? A : first(approximate_state((R, A), trunc(D); rot_invariance = true)))
        n >>= 1
        n > 0 && (A = first(approximate_state((A, A), trunc(D); rot_invariance = true)))
    end
    return R
end

function bp_values(O, g)
    v = bp_expectation_value(O, model_observables(model(g, D_LOW)); init = :random, init_seed = 1, maxiter = 50_000, tol = 1.0e-12)
    return abs(real(v[1])), real(v[2])
end

function record(g, β, way, D, O, t)
    sz, sx = bp_values(O, g)
    @printf("g %.2f β %.3f %-22s D %d: BP |sz| %.6f  sx %.6f  (%.0f s)\n", g, β, way, D, sz, sx, t)
    flush(stdout)
    mkpath(dirname(OUT_CSV))
    isfile(OUT_CSV) || open(io -> println(io, "g,beta,way,D,sz,sx,time_s"), OUT_CSV, "w")
    open(io -> println(io, join((g, β, way, D, sz, sx, round(t; digits = 1)), ",")), OUT_CSV, "a")
end

function main()
    for (g, β) in POINTS
        for D in DS
            t = @elapsed O = evolve(g, β, D)
            record(g, β, "evolved", D, O, t)
        end
        t = @elapsed O = truncate_to(evolve(g, β, D_HIGH), g, D_LOW)
        record(g, β, "evolved_D$(D_HIGH)_truncated", D_LOW, O, t)
        t = @elapsed O = doubling(g, β, D_LOW)
        record(g, β, "doubling", D_LOW, O, t)
    end
end

main()
