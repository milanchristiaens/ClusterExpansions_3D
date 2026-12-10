# Is the error of the D_CE 3 PEPO at high β a limit of bond dimension 3, or of our truncation without environment (NoEnvTruncation)?
# We evolve a reference PEPO (D_CE 6 by default) at g = 4.5 and truncate it once to D = 3, 4, 5, with NoEnvTruncation and in the BP gauge of the
# norm network Tr(O†O), and compare with the step-by-step D_CE 3 PEPO: per-site fidelity 1 - F against the reference and the BP values of σᶻ, σˣ.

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

include(joinpath(@__DIR__, "..", "..", "initial_pepos", "pepo_files.jl"))
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "model_pepos.jl"))

# ======================================================================================================================
# Settings (environment variables may replace them)
# ======================================================================================================================
const G_FIELD = parse(Float64, get(ENV, "CE_BPT_G", "4.5"))
const BETAS = sort(parse.(Float64, split(get(ENV, "CE_BPT_BETAS", "0.39_0.55_0.75"), '_')))   # multiples of DBETA
const DBETA = 0.005
const D_REF = parse(Int, get(ENV, "CE_BPT_DREF", "6"))            # D_CE 6 is within about 1e-6 of D_CE 8 in 1 - F at β 0.75
const D_STEP = 3                                                     # the PEPO of the model runs
const TRUNC_DS = parse.(Int, split(get(ENV, "CE_BPT_DS", "3_4_5"), '_'))
const GAUGE_SEEDS = 1:8              # BP starts of the norm network; we keep one fixed point per Z2 sector and average them
const GAUGE_MAXITER = 5_000
const GAUGE_TOL = 1.0e-10
const PINV_TOL = 1.0e-12             # relative cutoff of the eigenvalues of the bond Gram matrices
const FID_MAXITER = 5_000
const FID_TOL = 1.0e-9
const OBS_MAXITER = 50_000
const OBS_TOL = 1.0e-12
const OUT_CSV = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "checks", "pepo_fidelity", "bp_truncation.csv"))
# ======================================================================================================================

model(D) = (; kind = :ising, J = 1.0, g = G_FIELD, D_CE = D, dbeta = DBETA, betas = BETAS, betas_high = Float64[])
noenv_once(O, I, D) = first(approximate_state((O, I), NoEnvTruncation(truncrank(D)); rot_invariance = true))   # I: the PEPO at β = 0

# ----------------------------------------------------------------------------------------------------------------------
# BP on a double-layer network as in check_pepo_fidelity.jl: arrays x[p, p', U, N, E, D, S, W] and yt (same legs); the message on leg k is a
# D_x × D_y matrix μ[a, b] (a on x, b on yt), and μs[k] is the message that comes in on leg k.
# ----------------------------------------------------------------------------------------------------------------------
const OPP = (4, 5, 6, 1, 2, 3)

function apply_leg(T, M, pos)
    L, R = prod(size(T)[1:(pos - 1)]; init = 1), prod(size(T)[(pos + 1):end]; init = 1)
    T3 = reshape(T, L, size(T, pos), R)
    @tensor O3[l, b, r] := T3[l, a, r] * M[a, b]
    return reshape(O3, (size(T)[1:(pos - 1)]..., size(M, 2), size(T)[(pos + 1):end]...))
end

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

function bp_double(x, yt; seed, maxiter, tol)
    rng = Random.Xoshiro(seed)
    μs = [normalize(randn(rng, size(x, k + 2), size(yt, k + 2))) for k in 1:6]
    ϵ, it = Inf, 0
    while it < maxiter && ϵ > tol
        it += 1
        new = similar(μs)
        Threads.@threads for k in 1:6
            μ = normalize(contract_except(x, yt, μs, OPP[k]))
            s = dot(μs[k], μ)
            new[k] = abs(s) > 0 ? μ * (conj(s) / abs(s)) : μ
        end
        ϵ = maximum(norm(new[k] - μs[k]) for k in 1:6)
        μs = new
    end
    return μs, it, ϵ
end

# in BP the six messages run on the Julia threads
function with_one_blas_thread(f)
    n = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    try
        return f()
    finally
        BLAS.set_num_threads(n)
    end
end

# ln λ per site of Tr(X·Y) (Bethe), as bp_log_lambda of check_pepo_fidelity.jl
function log_lambda(X, Y)
    x = convert(Array, X)
    yt = permutedims(convert(Array, Y), (2, 1, 3, 4, 5, 6, 7, 8))
    μs, it, ϵ = with_one_blas_thread(() -> bp_double(x, yt; seed = 1, maxiter = FID_MAXITER, tol = FID_TOL))
    z_site = dot(contract_except(x, yt, μs, 1), μs[1])
    z_bonds = sum(log(abs(dot(μs[k], μs[OPP[k]]))) for k in 1:3)
    return log(abs(z_site)) - z_bonds, it, ϵ
end

# ----------------------------------------------------------------------------------------------------------------------
# Truncation in the BP gauge of Tr(O†O). On the bond between leg k of a site and leg OPP[k] of its neighbour, |O⟩ = Σ_a |ψ_L^a⟩|ψ_R^a⟩, and the
# BP messages give the Gram matrices G[a', a] = ⟨ψ^a'|ψ^a⟩ = transpose(μ)[a', a] of both halves. With G_L = A², G_R = B² the bond in orthonormal
# bases is the matrix A Bᵀ = U S V†; we keep the D largest singular values and put P_L = A⁺ U √S on leg k and P_R = √S V† (B⁺)ᵀ on leg OPP[k].
# ----------------------------------------------------------------------------------------------------------------------

function gram(μ)
    t = tr(μ)
    G = transpose(μ * (abs(t) > 0 ? conj(t) / abs(t) : 1))
    G = (G + G') / 2
    return G / real(tr(G))
end

# the Gram matrices (G_L, G_R) of the three bond directions, averaged over the Z2 sectors found among the BP starts
function bond_grams(x)
    σz = reshape([1.0, -1.0], 2, 1, 1, 1, 1, 1, 1, 1)
    found = Dict{Int, Any}()
    for seed in GAUGE_SEEDS
        μs, it, ϵ = with_one_blas_thread(() -> bp_double(x, conj(x); seed, maxiter = GAUGE_MAXITER, tol = GAUGE_TOL))
        ϵ > GAUGE_TOL && @warn "norm-network BP (seed $seed) not converged: ϵ = $ϵ after $it iterations"
        m = real(dot(contract_except(x .* σz, conj(x), μs, 1), μs[1]) / dot(contract_except(x, conj(x), μs, 1), μs[1]))
        sector = abs(m) < 1.0e-6 ? 0 : Int(sign(m))
        haskey(found, sector) || (found[sector] = (; μs, m, it))
        ((haskey(found, 1) && haskey(found, -1)) || haskey(found, 0)) && break
    end
    sectors = haskey(found, 0) ? [0] : sort(collect(keys(found)))
    grams = [(sum(gram(found[s].μs[OPP[k]]) for s in sectors) / length(sectors), sum(gram(found[s].μs[k]) for s in sectors) / length(sectors))
             for k in 1:3]
    return grams, [found[s].m for s in sectors]
end

function sqrt_and_pinv(G)
    λ, V = eigen(Hermitian(G))
    λ = max.(λ, 0.0)
    cut = PINV_TOL * maximum(λ)
    return V * Diagonal(sqrt.(λ)) * V', V * Diagonal([l > cut ? 1 / sqrt(l) : 0.0 for l in λ]) * V'
end

function bp_gauge_once(O, D, grams)
    p = pack_tensor(O)
    t = p.data
    discarded = Float64[]
    for k in 1:3
        A, Ai = sqrt_and_pinv(grams[k][1])
        B, Bi = sqrt_and_pinv(grams[k][2])
        F = svd(A * transpose(B))
        Dk = min(D, length(F.S))
        sq = Diagonal(sqrt.(F.S[1:Dk]))
        PL = Ai * F.U[:, 1:Dk] * sq
        PR = sq * F.Vt[1:Dk, :] * transpose(Bi)
        t = apply_leg(apply_leg(t, PL, k + 2), Matrix(transpose(PR)), OPP[k] + 2)
        push!(discarded, sum(abs2, F.S[(Dk + 1):end]) / sum(abs2, F.S))
    end
    return unpack_tensor((; cod = p.cod, dom = [(size(t, i + 2), p.dom[i][2]) for i in 1:6], data = t)), discarded
end

# ----------------------------------------------------------------------------------------------------------------------

function record(row)
    mkpath(dirname(OUT_CSV))
    isfile(OUT_CSV) || open(io -> println(io, join(keys(row), ",")), OUT_CSV, "w")
    open(io -> println(io, join(values(row), ",")), OUT_CSV, "a")
end

function main()
    run = Dates.format(now(), "yyyymmdd_HHMM")
    obss = model_observables(model(D_STEP))
    I0 = ClusterExpansions.evolution_operator_cubic(model_ce(model(D_STEP)), 0.0; T_conv = Float64)
    t = @elapsed refs = build_model_pepos(model(D_REF))
    @printf("g %.2f: reference D_CE %d (Δβ %.4f) at β %s in %.0f s\n", G_FIELD, D_REF, DBETA, join(BETAS, ", "), t)
    t = @elapsed steps = build_model_pepos(model(D_STEP))
    @printf("step-by-step D_CE %d in %.0f s\n", D_STEP, t)
    flush(stdout)
    for (i, β) in enumerate(BETAS)
        R = refs[i]
        lnRR = log_lambda(R, R)
        t = @elapsed (grams, ms) = bond_grams(convert(Array, R))
        @printf("\nβ %.3f: BP gauge from %d sector(s), doubled-network ⟨σᶻ⟩ %s (%.0f s)\n", β, length(ms), join((@sprintf("%+.4f", m) for m in ms), " "), t)
        cases = Any[("reference_D$(D_REF)", R, Float64[]), ("step_D$(D_STEP)", steps[i], Float64[])]
        for D in TRUNC_DS
            push!(cases, ("noenv_once_D$D", noenv_once(R, I0, D), Float64[]))
            Ob, disc = bp_gauge_once(R, D, grams)
            push!(cases, ("bpgauge_once_D$D", Ob, disc))
        end
        for (name, O, disc) in cases
            t1 = time()
            lnAB, itAB, ϵAB = log_lambda(O, R)
            lnAA, itAA, ϵAA = log_lambda(O, O)
            lnF = lnAB - (lnAA + lnRR[1]) / 2
            vals, _, ϵs = bp_expectation_value(O, obss; init = :random, init_seed = 1, maxiter = OBS_MAXITER, tol = OBS_TOL, return_messages = true)
            ϵ = max(ϵAB, ϵAA, lnRR[3])
            @printf("β %.3f %-20s 1-F %.3e  |σᶻ| %.5f  σˣ %.5f  (fid ϵ %.1e, obs ϵ %.1e%s, %.0f s)\n", β, name, -expm1(lnF), abs(real(vals[1])),
                    real(vals[2]), ϵ, ϵs[end], isempty(disc) ? "" : @sprintf(", discarded %.1e", maximum(disc)), time() - t1)
            flush(stdout)
            record((; run, g = G_FIELD, beta = β, case = name, D_ref = D_REF, dbeta = DBETA, lnF, infidelity = -expm1(lnF), sz_abs = abs(real(vals[1])),
                      sx = real(vals[2]), fid_eps = ϵ, obs_eps = ϵs[end], discarded = isempty(disc) ? NaN : maximum(disc), sectors = length(ms)))
        end
    end
end

main()
