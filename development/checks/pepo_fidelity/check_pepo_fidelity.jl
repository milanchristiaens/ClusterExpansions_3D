# How close are our approximate PEPOs of ρ(β) = e^{-βH} to a reference PEPO, for every β? We measure the per-site fidelity
# F = λ_AB / √(λ_AA λ_BB), where λ_XY is the value per site of the network Tr(X·Y) in the Bethe approximation (BP), and save 1 - F.
# For g = 0 the reference is the exact PEPO; for g ≠ 0 it is the CE PEPO with the largest D_CE at the smallest Δβ.

using TensorKit
using TensorKitTensors
using MPSKit
using PEPSKit
using ClusterExpansions
using LinearAlgebra
using JLD2
using Random
using Printf
using Dates

include(joinpath(@__DIR__, "..", "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "pepos.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "run_tools.jl"))

# ======================================================================================================================
# Settings (a Hortense job may pass CE_FID_GS, the g separated by _)
# ======================================================================================================================
const GS = parse.(Float64, split(get(ENV, "CE_FID_GS", "0_4.5"), '_'))
# Per g: the β (multiples of every Δβ used), the reference and the cases. kind :evolve = evolved in steps of dbeta at bond dimension D,
# :doubling = ρ(dbeta) squared up to β (binary expansion), :truncated = evolved at D_high and truncated once to D at the end.
const SETTINGS = Dict(
    0.0 => (; betas = collect(0.02:0.02:0.40), beta_c = 0.2217,
            reference = (; kind = :exact),
            cases = [(; kind = :evolve, D = 2, dbeta = 0.01), (; kind = :evolve, D = 2, dbeta = 0.005), (; kind = :evolve, D = 2, dbeta = 0.0025),
                     (; kind = :evolve, D = 2, dbeta = 0.00125), (; kind = :evolve, D = 3, dbeta = 0.005), (; kind = :evolve, D = 4, dbeta = 0.005),
                     (; kind = :doubling, D = 2, dbeta = 0.005), (; kind = :truncated, D = 2, dbeta = 0.005, D_high = 4)]),
    4.5 => (; betas = sort(vcat(collect(0.05:0.05:0.75), [0.37, 0.38, 0.39])), beta_c = 0.3845,
            reference = (; kind = :evolve, D = 8, dbeta = 0.000625),
            cases = [[(; kind = :evolve, D, dbeta = 0.005) for D in 3:8];
                     [(; kind = :evolve, D, dbeta = db) for D in (3, 6, 8) for db in (0.01, 0.0025, 0.00125)];   # Δβ ladders
                     (; kind = :doubling, D = 3, dbeta = 0.005); (; kind = :truncated, D = 3, dbeta = 0.005, D_high = 8)]),
)
const BP_MAXITER = 5_000
const BP_TOL = 1.0e-9                  # ln λ is stationary at the fixed point, so its error is of order BP_TOL²
const BP_SEED = 1
# ======================================================================================================================

tfim_name(g) = "tfim_g" * (isinteger(g) ? string(Int(g)) : string(g))
model(g, D, dbeta) = (; kind = :ising, J = 1.0, g, D_CE = D, dbeta)
trunc(D) = NoEnvTruncation(truncrank(D))
case_name(c) = c.kind === :exact ? "exact" :
               c.kind === :evolve ? "D$(c.D)_dbeta$(c.dbeta)" :
               c.kind === :doubling ? "doubling_D$(c.D)_dbeta$(c.dbeta)" : "D$(c.D_high)to$(c.D)_dbeta$(c.dbeta)"

# The PEPOs of the case c at all β of betas (evolved PEPOs are kept in `cache`, so the truncated case and the reference reuse them)
function pepos(g, c, betas, cache)
    c.kind === :exact && return [exact_ising_pepo(β) for β in betas]
    if c.kind === :evolve
        return get!(() -> build_pepos(model(g, c.D, c.dbeta); betas), cache, (c.D, c.dbeta))
    elseif c.kind === :truncated
        high = pepos(g, (; kind = :evolve, D = c.D_high, dbeta = c.dbeta), betas, cache)
        I = ClusterExpansions.evolution_operator_cubic(model_ce(model(g, c.D, c.dbeta)), 0.0; T_conv = Float64)
        return [first(approximate_state((O, I), trunc(c.D); rot_invariance = true)) for O in high]
    else
        return [doubling(g, β, c.D, c.dbeta) for β in betas]
    end
end

# ρ(n dbeta) from ρ(dbeta) by squaring (binary expansion of n)
function doubling(g, β, D, dbeta)
    n = round(Int, β / dbeta)
    A = only(build_pepos(model(g, D, dbeta); betas = [dbeta]))
    R = nothing
    while n > 0
        isodd(n) && (R = R === nothing ? A : first(approximate_state((R, A), trunc(D); rot_invariance = true)))
        n >>= 1
        n > 0 && (A = first(approximate_state((A, A), trunc(D); rot_invariance = true)))
    end
    return R
end

# ----------------------------------------------------------------------------------------------------------------------
# BP for the network Tr(X·Y): on every leg the message is a D_X × D_Y matrix, so we never build the (D_X D_Y)^6 tensor.
# Arrays of the PEPOs have the legs (p, p', U, N, E, D, S, W); yt is Y with p and p' swapped, so that Σ_{p,p'} x[p,p',..] yt[p,p',..] = Tr(X·Y).
# ----------------------------------------------------------------------------------------------------------------------
const OPP = (4, 5, 6, 1, 2, 3)

# replace the index at position pos of T by the second index of M: T'[.., b, ..] = Σ_a T[.., a, ..] M[a, b]
function apply_leg(T, M, pos)
    L, R = prod(size(T)[1:(pos - 1)]; init = 1), prod(size(T)[(pos + 1):end]; init = 1)
    T3 = reshape(T, L, size(T, pos), R)
    @tensor O3[l, b, r] := T3[l, a, r] * M[a, b]
    return reshape(O3, (size(T)[1:(pos - 1)]..., size(M, 2), size(T)[(pos + 1):end]...))
end

# the network of one site with the messages on all legs except f: a D_X × D_Y matrix on leg f
function contract_except(x, yt, μs, f)
    Z = x
    for j in 1:6
        j == f || (Z = apply_leg(Z, μs[j], j + 2))
    end
    perm = (f + 2, (k for k in 1:8 if k != f + 2)...)
    Zm = reshape(permutedims(Z, perm), size(Z, f + 2), :)
    Ym = reshape(permutedims(yt, perm), size(yt, f + 2), :)
    return Zm * transpose(Ym)
end

# ln λ per site of Tr(X·Y) at the BP fixed point: ln z_site - Σ over the three bonds of a site of ln z_bond
function bp_log_lambda(X, Y)
    nblas = BLAS.get_num_threads()
    BLAS.set_num_threads(1)              # in BP the six messages run on the Julia threads
    try
        return _bp_log_lambda(X, Y)
    finally
        BLAS.set_num_threads(nblas)
    end
end

function _bp_log_lambda(X, Y)
    x = convert(Array, X)
    yt = permutedims(convert(Array, Y), (2, 1, 3, 4, 5, 6, 7, 8))
    rng = Random.Xoshiro(BP_SEED)
    μs = [normalize(randn(rng, size(x, k + 2), size(yt, k + 2))) for k in 1:6]
    ϵ, it = Inf, 0
    while it < BP_MAXITER && ϵ > BP_TOL
        it += 1
        new = similar(μs)
        Threads.@threads for k in 1:6
            μ = normalize(contract_except(x, yt, μs, OPP[k]))
            s = dot(μs[k], μ)
            new[k] = abs(s) > 0 ? μ * (conj(s) / abs(s)) : μ   # the phase of the old message
        end
        ϵ = maximum(norm(new[k] - μs[k]) for k in 1:6)
        μs = new
    end
    z_site = dot(contract_except(x, yt, μs, 1), μs[1])
    z_bonds = sum(log(abs(dot(μs[k], μs[OPP[k]]))) for k in 1:3)
    return log(abs(z_site)) - z_bonds, it, ϵ
end

function record(row)
    path = joinpath(mkpath(model_data_dir("checks/pepo_fidelity", tfim_name(row.g))), "results.csv")
    isfile(path) || open(io -> println(io, join(keys(row), ",")), path, "w")
    open(io -> println(io, join(values(row), ",")), path, "a")
end

function main()
    run = Dates.format(now(), "yyyymmdd_HHMM")
    for g in GS
        S = SETTINGS[g]
        cache = Dict{Any,Any}()
        t = @elapsed refs = pepos(g, S.reference, S.betas, cache)
        @printf("g %.2f: reference %s built in %.0f s\n", g, case_name(S.reference), t)
        lnRR = [bp_log_lambda(R, R) for R in refs]
        for c in S.cases
            t0 = time()
            Os = pepos(g, c, S.betas, cache)
            for (i, β) in enumerate(S.betas)
                t1 = time()
                lnAB, itAB, ϵAB = bp_log_lambda(Os[i], refs[i])
                lnAA, itAA, ϵAA = bp_log_lambda(Os[i], Os[i])
                lnF = lnAB - (lnAA + lnRR[i][1]) / 2
                its = max(itAB, itAA, lnRR[i][2])
                ϵ = max(ϵAB, ϵAA, lnRR[i][3])
                @printf("g %.2f β %.3f %-24s 1-F %.3e  (BP %d it, ϵ %.1e, %.0f s)\n", g, β, case_name(c), -expm1(lnF), its, ϵ, time() - t1)
                flush(stdout)
                record((; run, g, beta = β, case = case_name(c), kind = c.kind, D = c.D, dbeta = c.dbeta, reference = case_name(S.reference),
                          lnF, infidelity = -expm1(lnF), bp_iters = its, bp_eps = ϵ, converged = ϵ <= BP_TOL, time_s = round(time() - t1; digits = 1)))
            end
            @printf("g %.2f %s: %.0f s\n", g, case_name(c), time() - t0)
        end
    end
end

main()
