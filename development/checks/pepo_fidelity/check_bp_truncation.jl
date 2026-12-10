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
const GAUGE_SEEDS = 1:8              # BP starts of a network; we keep one fixed point per Z2 sector and average them
const GAUGE_MAXITER = 5_000
const GAUGE_TOL = 1.0e-10
const PINV_TOL = 1.0e-12             # relative cutoff of the eigenvalues of the bond Gram matrices
const SC_MAXITER = parse(Int, get(ENV, "CE_BPT_SC_MAXITER", "20"))   # rounds of the self-consistent truncation
const SC_RTOL = 1.0e-3               # we stop when 1 - F changes by less than this fraction
const FID_MAXITER = 5_000
const FID_TOL = 1.0e-9
const OBS_MAXITER = 50_000
const OBS_TOL = 1.0e-12
const OUT_CSV = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "checks", "pepo_fidelity", "bp_truncation_runs.csv"))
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

# μ0: start messages (e.g. those of the previous round); otherwise a random start from the seed
function bp_double(x, yt; seed = 1, maxiter, tol, μ0 = nothing)
    rng = Random.Xoshiro(seed)
    μs = μ0 === nothing ? [normalize(randn(rng, size(x, k + 2), size(yt, k + 2))) for k in 1:6] : copy(μ0)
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

# ln F = ln λ_AB - (ln λ_AA + ln λ_BB) / 2
function log_fidelity(A, B, lnBB)
    lnAB, _, ϵAB = log_lambda(A, B)
    lnAA, _, ϵAA = log_lambda(A, A)
    return lnAB - (lnAA + lnBB) / 2, max(ϵAB, ϵAA)
end

# The Z2 sectors of the double-layer network (x, yt): the doubled-network ⟨σᶻ⟩ of x tells the sector of a BP fixed point. We return one fixed point
# per sector (two when BP breaks the symmetry, one when it does not). starts: the fixed points of the previous round, one per sector.
function sector_fixed_points(x, yt; starts = nothing)
    σz = reshape([1.0, -1.0], 2, 1, 1, 1, 1, 1, 1, 1)
    mag(μs) = real(dot(contract_except(x .* σz, yt, μs, 1), μs[1]) / dot(contract_except(x, yt, μs, 1), μs[1]))
    sector(m) = abs(m) < 1.0e-6 ? 0 : Int(sign(m))
    run(; kw...) = with_one_blas_thread(() -> bp_double(x, yt; maxiter = GAUGE_MAXITER, tol = GAUGE_TOL, kw...))
    found = Dict{Int, Any}()
    add!(μs, it, ϵ) = (ϵ > GAUGE_TOL && @warn "BP not converged: ϵ = $ϵ after $it iterations"; m = mag(μs); haskey(found, sector(m)) || (found[sector(m)] = (; μs, m)))
    done() = (haskey(found, 1) && haskey(found, -1)) || haskey(found, 0)
    if starts !== nothing
        for s in starts
            add!(run(; μ0 = s.μs)...)
        end
    end
    for seed in GAUGE_SEEDS
        done() && break
        add!(run(; seed)...)
    end
    return haskey(found, 0) ? [found[0]] : [found[s] for s in sort(collect(keys(found)))]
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

# phase and scale of an environment matrix fixed by its trace (not made Hermitian)
phase_fixed(M) = (t = tr(M); abs(t) > 0 ? M * (conj(t) / abs(t)^2) : M)

# the Gram matrices (G_L, G_R) of the three bond directions, averaged over the Z2 sectors
function bond_grams(fps)
    return [(sum(gram(fp.μs[OPP[k]]) for fp in fps) / length(fps), sum(gram(fp.μs[k]) for fp in fps) / length(fps)) for k in 1:3]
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
# Symmetric version: the cube symmetry makes the environments of all six legs equal, so we average them and use one projector P on every leg.
# With the Gram matrix N = A² of the truncated halves and the overlap matrix M[a', a] = ⟨ψ'^a'|ψ^a⟩ of a truncated with an exact half, the best
# rank-D bond matrix in orthonormal bases is the truncation of T = A⁺ M Mᵀ (A⁺)ᵀ. T is symmetric, so T = W S Wᵀ (Takagi) and P = A⁺ W √S.
# Without truncation elsewhere (N = M = G) this is the BP gauge above with A = B.
# ----------------------------------------------------------------------------------------------------------------------

# Takagi factorization of a complex symmetric T = W S Wᵀ, as takagi_trunc of src/time_evolution/local_truncation.jl
function takagi(T)
    F = svd(T)
    Z = F.U' * conj(F.V)
    W = F.U * sqrt(Z)
    return W, F.S
end

function sym_projector(N, M, D)
    A, Ai = sqrt_and_pinv((N + N') / 2)
    T = Ai * M * transpose(M) * transpose(Ai)
    T = (T + transpose(T)) / 2
    W, S = takagi(T)
    Dk = min(D, length(S))
    P = Ai * W[:, 1:Dk] * Diagonal(sqrt.(S[1:Dk]))
    return P / norm(P), S, sum(abs2, S[(Dk + 1):end]) / sum(abs2, S)
end

# P on the legs `legs` of the array x
apply_all(x, P, legs = 1:6) = foldl((t, k) -> apply_leg(t, P, k + 2), legs; init = x)

# The averaged environment of one leg: Σ over sectors and legs k of ⟨bra half|ket half⟩ through leg k. The ket is x (all legs untruncated, or truncated
# when P_ket is given) and the bra has P on every leg except k.
function leg_environment(x, P_bra, fps; P_ket = nothing, hermitian)
    acc = nothing
    for fp in fps, k in 1:6
        ket = P_ket === nothing ? x : apply_all(x, P_ket, setdiff(1:6, k))
        bra = P_bra === nothing ? x : apply_all(x, P_bra, setdiff(1:6, k))
        E = phase_fixed(transpose(contract_except(ket, conj(bra), fp.μs, k)))
        hermitian && (E = (E + E') / 2)
        acc = acc === nothing ? E : acc + E
    end
    return acc / (6 * length(fps))
end

to_tensor(O, t) = (p = pack_tensor(O); unpack_tensor((; cod = p.cod, dom = [(size(t, i + 2), p.dom[i][2]) for i in 1:6], data = t)))

# ----------------------------------------------------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------------------------------------------------

# the largest relative change of O under the cube symmetries (the generators of nishino_okunishi_init, on the virtual legs)
function cube_defect(O)
    a = convert(Array, O)
    size(a, 3) == size(a, 4) == size(a, 5) == size(a, 6) == size(a, 7) == size(a, 8) || return NaN
    perms = ((2, 1, 3, 5, 4, 6), (3, 2, 1, 6, 5, 4), (1, 3, 2, 4, 6, 5), (4, 5, 6, 1, 2, 3), (4, 2, 3, 1, 5, 6))
    return maximum(norm(permutedims(a, (1, 2, (p .+ 2)...)) - a) / norm(a) for p in perms)
end

# 1 - F between O and σˣ O σˣ (the spin-flipped operator): zero for a Z2-symmetric ρ, whatever the gauge
function z2_defect(O)
    p = pack_tensor(O)
    Of = unpack_tensor((; p..., data = p.data[[2, 1], [2, 1], :, :, :, :, :, :]))
    lnAA = log_lambda(O, O)[1]
    return -expm1(log_lambda(O, Of)[1] - lnAA)
end

# ----------------------------------------------------------------------------------------------------------------------

function record(row)
    mkpath(dirname(OUT_CSV))
    isfile(OUT_CSV) || open(io -> println(io, join(keys(row), ",")), OUT_CSV, "w")
    open(io -> println(io, join(values(row), ",")), OUT_CSV, "a")
end

# The self-consistent truncation, from P0: every round we compute BP of ⟨O'|O'⟩ and of ⟨O'|O⟩ for the current O' = O with P on all legs, the
# environments N and M of one leg from them, and a new P. We keep the P with the best 1 - F.
function self_consistent(x, R, lnRR, P0, D, β)
    P, bestP, bestdisc = P0, P0, NaN
    lnF, _ = log_fidelity(to_tensor(R, apply_all(x, P0)), R, lnRR)
    best, prev = lnF, lnF
    fn, fm = nothing, nothing
    rounds, disc = 0, NaN
    for it in 1:SC_MAXITER
        xp = apply_all(x, P)
        fn = sector_fixed_points(xp, conj(xp); starts = fn)
        fm = sector_fixed_points(x, conj(xp); starts = fm)
        N = leg_environment(x, P, fn; P_ket = P, hermitian = true)
        M = leg_environment(x, P, fm; hermitian = false)
        P, _, disc = sym_projector(N, M, D)
        lnF, ϵ = log_fidelity(to_tensor(R, apply_all(x, P)), R, lnRR)
        rounds = it
        @printf("β %.3f   bpsc_D%d round %2d: 1-F %.3e  (sectors %d/%d, fid ϵ %.1e)\n", β, D, it, -expm1(lnF), length(fn), length(fm), ϵ)
        flush(stdout)
        lnF > best && ((best, bestP, bestdisc) = (lnF, P, disc))
        # all bonds get the new P at once, so the rounds can drift away from the best P: we stop as soon as a round is worse
        (lnF < best || abs(lnF - prev) < SC_RTOL * abs(prev)) && break
        prev = lnF
    end
    return to_tensor(R, apply_all(x, bestP)), rounds, bestdisc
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
        x = convert(Array, R)
        lnRR = log_lambda(R, R)
        t = @elapsed begin
            fps = sector_fixed_points(x, conj(x))
            grams = bond_grams(fps)
            G = leg_environment(x, nothing, fps; hermitian = true)
        end
        # how much the six leg environments of one sector differ (zero for an exactly cube-symmetric O)
        asym = maximum(maximum(norm(gram(fp.μs[k]) - gram(fp.μs[1])) for k in 2:6) / norm(gram(fp.μs[1])) for fp in fps)
        _, S0, _ = sym_projector(G, G, D_REF)
        @printf("\nβ %.3f: BP gauge from %d sector(s), doubled-network ⟨σᶻ⟩ %s, leg environments differ by %.1e (%.0f s)\n", β, length(fps),
                join((@sprintf("%+.4f", fp.m) for fp in fps), " "), asym, t)
        @printf("β %.3f: bond spectrum s²/Σs² (symmetric BP gauge) %s\n", β, join((@sprintf("%.2e", s^2 / sum(abs2, S0)) for s in S0), " "))
        cases = Any[("reference_D$(D_REF)", R, NaN, 0), ("step_D$(D_STEP)", steps[i], NaN, 0)]
        for D in TRUNC_DS
            push!(cases, ("noenv_once_D$D", noenv_once(R, I0, D), NaN, 0))
            Ob, disc = bp_gauge_once(R, D, grams)
            push!(cases, ("bpgauge_once_D$D", Ob, maximum(disc), 0))
            P0, _, disc0 = sym_projector(G, G, D)
            push!(cases, ("bpsym_once_D$D", to_tensor(R, apply_all(x, P0)), disc0, 0))
            t = @elapsed (Osc, rounds, disc_sc) = self_consistent(x, R, lnRR[1], P0, D, β)
            @printf("β %.3f   bpsc_D%d: %d rounds in %.0f s\n", β, D, rounds, t)
            push!(cases, ("bpsc_D$D", Osc, isnan(disc_sc) ? disc0 : disc_sc, rounds))
        end
        for (name, O, disc, rounds) in cases
            t1 = time()
            lnF, ϵ = log_fidelity(O, R, lnRR[1])
            ϵ = max(ϵ, lnRR[3])
            vals, _, ϵs = bp_expectation_value(O, obss; init = :random, init_seed = 1, maxiter = OBS_MAXITER, tol = OBS_TOL, return_messages = true)
            cd, zd = cube_defect(O), z2_defect(O)
            @printf("β %.3f %-20s 1-F %.3e  |σᶻ| %.5f  σˣ %.5f  cube %.1e  Z2 %.1e  (fid ϵ %.1e, obs ϵ %.1e%s, %.0f s)\n", β, name, -expm1(lnF),
                    abs(real(vals[1])), real(vals[2]), cd, zd, ϵ, ϵs[end], isnan(disc) ? "" : @sprintf(", discarded %.1e", disc), time() - t1)
            flush(stdout)
            record((; run, g = G_FIELD, beta = β, case = name, D_ref = D_REF, dbeta = DBETA, lnF, infidelity = -expm1(lnF), sz_abs = abs(real(vals[1])),
                      sx = real(vals[2]), cube_defect = cd, z2_defect = zd, fid_eps = ϵ, obs_eps = ϵs[end], discarded = disc, sc_rounds = rounds,
                      sectors = length(fps), env_asym = asym))
        end
    end
end

main()
