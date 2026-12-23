# The projectors of CTMRG3DOctant from the whole cube of eight enlarged octants (corner_projector = :full, face_projector = :full) instead of from one octant.
# Cutting one corner bond F of this cube gives the density matrix ρ_F of Nishino and Okunishi, the exact environment of that bond in the (2,2,2) cube.
# We never build the F⁴ tensor: with the wedge W̃ (two octants glued on one face) the cube is the trace of W̃W̃ᵀW̃W̃ᵀ, so its leading singular vectors are enough.
# :full keeps the states with the largest weight in the partition function of the cube, mostly fluctuations of far layers, and ends at the BP value. face_projector = :fold
# keeps what the central site sees: it maximizes the fidelity of the half cube with the truncated bond (the bond is cut in one half of the cube and in its mirror image).

const FULL_CTOL = 1.0e-4       # directions of F whose singular value in the octant is below FULL_CTOL · the largest one are left out (weight FULL_CTOL²)
const FULL_BLOCK = 64          # number of singular vectors of W̃ in the first step; later steps keep the ones with a weight above FULL_RTOL
const FULL_RTOL = 1.0e-9
const FULL_TOL = 1.0e-7        # the sweeps stop when the weights σ⁴ change less than this (relative)
const FULL_MAXSWEEPS = 12
const FOLD_CTOL = 1.0e-5       # as FULL_CTOL, for face_projector = :fold (its infidelities are small)
const FOLD_RIDGE = 1.0e-7      # weight of |M|² in the fidelity: without it directions that the central site does not see get arbitrary large or small values
const FOLD_MAXITER = 300
const FOLD_WEAK = (0.25, 0.75)  # directions with d below the first value are weak, above the second one strong
const FOLD_CORNER = 64         # corner_projector = :fold optimizes P_c in the FOLD_CORNER directions of F with the largest weight in the octant

# The enlarged octant Q in the basis U of its own numerically nonzero directions: Q ≈ G·(U ⊗ U ⊗ U), G of size r³
function _full_compressed_octant(e, a, o, B, M; ctol = FULL_CTOL)
    ev = eigen(_octant_rho_dense(M, e, a, o))
    keep = [i for i in length(ev.values):-1:1 if ev.values[i] > ctol^2 * ev.values[end]]
    U = ev.vectors[:, keep]
    F, r = size(U)
    W3 = reshape(_octant_QtV(U, B, e, a, o), F, F, r)
    T1 = reshape(transpose(U) * reshape(W3, F, F * r), r, F, r)
    G = reshape(reshape(permutedims(T1, (3, 1, 2)), r * r, F) * U, r, r, r)
    return G / norm(G), U
end

# W̃[(x1, x2), (z1, z2)] = Σ_y G[x1, y, z1]·G[x2, y, z2] times a block V of size r² × k, and W̃ᵀ times a block
function _wedge_mul(G, V)
    r = size(G, 1)
    G1, G2, W = reshape(G, r * r, r), transpose(reshape(G, r, r * r)), similar(V)
    for s in axes(V, 2)
        T1 = G1 * reshape(view(V, :, s), r, r)
        mul!(reshape(view(W, :, s), r, r), reshape(T1, r, r * r), G2)
    end
    return W
end
function _wedge_tmul(G, W)
    r = size(G, 1)
    G1, G2, V = reshape(G, r, r * r), reshape(G, r * r, r), similar(W)
    for s in axes(W, 2)
        T1 = transpose(reshape(view(W, :, s), r, r)) * G1
        mul!(reshape(view(V, :, s), r, r), transpose(reshape(T1, r * r, r)), G2)
    end
    return V
end

# ρ_F[x1, x1'] = Σ_s σ_s⁴ Σ_x2 X_s[x1, x2]·X_s[x1', x2], with σ_s and X_s the singular values and left vectors of W̃ (block power method from V0).
# Also returns the right vectors with a weight above FULL_RTOL (the start of the next step), σ and X.
function _full_rho(G; V0 = nothing)
    r = size(G, 1)
    if V0 === nothing
        V0 = randn(Random.Xoshiro(1), eltype(G), r * r, min(FULL_BLOCK, r * r))
        V0[:, 1] = vec(Matrix{eltype(G)}(I, r, r))
    end
    V, σold = Matrix(qr(V0).Q), zeros(size(V0, 2))
    local σ, X, Y
    for _ in 1:FULL_MAXSWEEPS
        Q = Matrix(qr(_wedge_mul(G, V)).Q)
        dec = svd(_wedge_tmul(G, Q))
        σ, X, Y = dec.S, Q * dec.V, dec.U
        sum(abs, σ .^ 4 - σold .^ 4) < FULL_TOL * sum(σ .^ 4) && break
        σold, V = σ, Y
    end
    w = (σ ./ σ[1]) .^ 4
    ρ = zeros(eltype(G), r, r)
    for s in eachindex(σ)
        x = reshape(view(X, :, s), r, r)
        mul!(ρ, x, transpose(x), w[s], true)
    end
    return Symmetric((ρ + transpose(ρ)) / (2 * tr(ρ))), Y[:, 1:min(length(σ), count(>(FULL_RTOL), w) + 6)], σ, X
end

# The density matrix of one face bond (face leg and O leg) from ρ_F = U·ρ·Uᵀ: the other legs of F are closed, averaged over the two face bonds in F
function _full_face_rho(ρ, U, χ, p, D)
    ev = eigen(ρ)
    R = reshape(U * ev.vectors * Diagonal(sqrt.(max.(ev.values, 0))), χ, p, p, D, :)
    g1 = reshape(permutedims(R, (2, 4, 1, 3, 5)), p * D, :)
    g2 = reshape(permutedims(R, (3, 4, 1, 2, 5)), p * D, :)
    g = g1 * transpose(g1) + g2 * transpose(g2)
    return Symmetric(g / tr(g))
end

# The environment Γ[(k, k'), (b, b')] of one face bond (face leg and O leg, dimension n) that is cut in the half cube y > 0 (legs k, k') and in its mirror image
# y < 0 (b, b'). Γ = H·Hᵀ with H the half cube with the cut, whose part z < 0 is the wedge in its singular vectors X, so Γ stays positive when we leave out small σ.
function _fold_environment(σ, X, G, U, χ, p, D)
    r, n = size(U, 2), p * D
    U4 = reshape(permutedims(reshape(U, χ, p, p, D, r), (3, 4, 1, 2, 5)), n * χ * p, r)              # [(k, rest), x]
    A = permutedims(reshape(U4 * reshape(G, r, r * r), n, χ * p, r, r), (1, 3, 2, 4))                # [k, y, rest, z]
    A1, A2 = reshape(A, n * r * χ * p, r), transpose(reshape(A, n * r, χ * p * r))
    Γ = zeros(eltype(G), n * n, n * n)
    for s in eachindex(σ)
        w = (σ[s] / σ[1])^2
        w^2 < 1e-12 && break
        T1 = reshape(A1 * reshape(view(X, :, s), r, r), n * r, χ * p * r) * A2                       # [(k, y), (k', y')]
        H = reshape(permutedims(reshape(T1, n, r, n, r), (1, 3, 2, 4)), n * n, r * r)
        mul!(Γ, H, transpose(H), w, true)
    end
    d = [(j - 1) * n + j for j in 1:n]
    return Symmetric((Γ + transpose(Γ)) / (2 * sum(Γ[d, d])))
end

# The same for one corner bond F between two octants of the half cube y > 0: Γ[(k, k'), (b, b')] = Σ S[k, b, z1, w1]·Ω[z1, z2, w1, w2]·S[k', b', z2, w2], with S = Σ_y G·G and
# Ω = W̃·W̃ᵀ the other two octants and their mirror image. k runs over the n directions of F with the largest weight in the octant.
function _fold_corner_environment(σ, X, G, n)
    r = size(G, 1)
    Gk = G[1:n, :, :]
    S = zeros(eltype(G), n, n, r, r)
    @tensor S[k, b, z, w] = Gk[k, y, z] * Gk[b, y, w]
    Xw = X * Diagonal(σ ./ σ[1])
    Ω = permutedims(reshape(Xw * transpose(Xw), r, r, r, r), (1, 3, 2, 4))
    S2 = reshape(S, n * n, r * r)
    Γ = reshape(permutedims(reshape((S2 * reshape(Ω, r * r, r * r)) * transpose(S2), n, n, n, n), (1, 3, 2, 4)), n * n, n * n)
    d = [(j - 1) * n + j for j in 1:n]
    return Symmetric((Γ + transpose(Γ)) / (2 * sum(Γ[d, d])))
end

# (1 ⊗ L)ᵀ·Γ·(1 ⊗ L) and (R ⊗ 1)ᵀ·Γ·(R ⊗ 1)
function _reduce_left(Γ, L)
    n, p = size(L)
    T = reshape(transpose(L) * reshape(parent(Γ), n, :), p * n, n * n)
    return transpose(reshape(transpose(L) * reshape(permutedims(T, (2, 1)), n, :), p * n, p * n))
end
function _reduce_right(Γ, R)
    n, p = size(R)
    T = reshape(parent(Γ), n^3, n) * R                                                               # [(k, k'), b, q]
    T = permutedims(reshape(T, n * n, n * p), (2, 1))
    return transpose(reshape(reshape(T, n * p * n, n) * R, n * p, n * p))
end

# The weight of a kept direction: d^Ξ for the strong ones (d near 1), but d itself for the weak ones: a small Ξ would give these a much larger weight than in the maximum of F.
function _fold_weight(d, Ξ)
    s = clamp((d - FOLD_WEAK[1]) / (FOLD_WEAK[2] - FOLD_WEAK[1]), 0, 1)
    return d^(1 - (1 - Ξ) * s)
end

# The projector P (n × p') of a face bond that maximizes the fidelity F = ⟨M, g⟩² / ⟨M, Γ·M⟩ of the bond matrix M = P·Pᵀ, g = Γ·1 (full environment truncation, Evenbly 2018), by
# alternating least squares over the two sides of M from two starts. With the eigenvalues d of M we take P = V·√w, w = d^Ξ (weak directions: _fold_weight): Ξ = 1 is the maximum of F, Ξ = 0 the isometry on the same space.
function _fold_projector(Γ, P0, Ξ)
    n, p = size(P0)
    one_n, δ = Matrix{eltype(P0)}(I, n, n), FOLD_RIDGE * opnorm(Γ)
    gv = Γ * vec(one_n)
    g = (reshape(gv, n, n) + transpose(reshape(gv, n, n))) / 2
    quality(M) = dot(M, g)^2 / (dot(vec(M), Γ * vec(M)) + δ * sum(abs2, M))
    ridge_solve(A, b) = Symmetric((A + transpose(A)) / 2 + δ * I) \ b
    best, qbest = P0, quality(P0 * transpose(P0))
    for start in (P0, eigen(Symmetric(g)).vectors[:, n:-1:n-p+1])
        L, qold = Matrix(qr(start).Q), -1.0
        local M
        for _ in 1:FOLD_MAXITER
            R = Matrix(qr(transpose(reshape(ridge_solve(_reduce_left(Γ, L), vec(transpose(L) * g)), p, n))).Q)
            L2 = reshape(ridge_solve(_reduce_right(Γ, R), vec(g * R)), n, p)
            M = L2 * transpose(R)
            L, q = Matrix(qr(L2).Q), quality(M)
            abs(q - qold) < 1e-11 * q && break
            qold = q
        end
        ev = eigen(Symmetric((M + transpose(M)) / 2))
        keep = [i for i in n:-1:n-p+1 if ev.values[i] > 1e-6 * ev.values[end]]
        V, d = ev.vectors[:, keep], ev.values[keep]
        q = quality(V * Diagonal(d) * transpose(V))
        q >= qbest && ((best, qbest) = (V * Diagonal(sqrt.(_fold_weight.(d, Ξ))), q))
    end
    return best
end

# One step of CTMRG3DOctant with corner_projector = :full and/or face_projector = :full or :fold
function _full_ctmrgstep(env::CTMRG3DOctant, χn, pn)
    e, a, o = env.e, env.a, env.o
    χ, p, D = size(e, 1), size(e, 3), size(o, 1)
    kw = (; window = env.trunc_window, rtol = env.trunc_rtol, env.verbosity)
    B = @timeit to "octant: B = C·E·E·A" _octant_B(env.c, e, a)
    M = @timeit to "octant: M = B·Bᵀ" _octant_M(B)
    G, U = @timeit to "full: compressed octant" _full_compressed_octant(e, a, o, B, M; ctol = :fold in (env.face_projector, env.corner_projector) ? FOLD_CTOL : FULL_CTOL)
    V0 = nothing
    if env.full_state !== nothing && size(env.full_state[1], 1) == size(U, 1)      # the vectors of the last step in the new basis U
        A = transpose(U) * env.full_state[1]
        V0 = reduce(hcat, [vec(A * reshape(v, size(A, 2), :) * transpose(A)) for v in eachcol(env.full_state[2])])
    end
    ρ, Y, σ, X = @timeit to "full: ρ_F of the cube" _full_rho(G; V0)
    env.full_state = (U, Y)
    G1 = reshape(G, size(G, 1), :)
    Pc = _top_projector(env.corner_projector === :full ? ρ : Symmetric(G1 * transpose(G1)), χn; kw...)
    if env.corner_projector === :fold && size(G, 1) > χn
        n = min(size(G, 1), FOLD_CORNER)
        Pn = @timeit to "fold: P_c" _fold_projector(_fold_corner_environment(σ, X, G, n), Matrix(qr(Pc[1:n, :]).Q), env.corner_exponent)
        Pc = [Pn; zeros(eltype(Pn), size(G, 1) - n, size(Pn, 2))]
    end
    Pc = U * Pc
    WP = @timeit to "octant: Qᵀ·P_c (for C')" _octant_QtV(Pc, B, e, a, o)
    Pf = if env.face_projector === :full
        _top_projector(_full_face_rho(ρ, U, χ, p, D), pn; kw...)
    elseif env.face_projector === :fold
        P0 = _octant_face_projector_edge(e, a, o, Pc, WP, pn; lead = true, window = 0)
        p * D <= pn ? P0 : @timeit to "fold: P_f" _fold_projector(_fold_environment(σ, X, G, U, χ, p, D), P0, env.fold_exponent)
    else
        _octant_face_projector_edge(e, a, o, Pc, WP, pn; weighted = env.face_projector !== :unweighted, lead = env.face_projector === :lead_weighted, kw...)
    end
    @timeit to "octant: new C, E, A" _octant_renormalize(env, Pc, Pf, WP)
    return corner_spectrum(env)
end

# The free energy per site f = -ln(⟨ψ|T|ψ⟩ / ⟨ψ|ψ⟩) of the face tensor as a boundary PEPS ψ on the layer T, and ⟨obs⟩ of the site between ψ and its mirror image. For a real
# symmetric T, f is an upper bound of the exact value, so without knowing the answer the best projectors (fold_exponent) are the ones with the lowest f.
# The 2D CTMRG starts from random tensors and sometimes ends in a wrong fixed point: we only accept a value that two runs agree on.
function boundary_free_energy(PEPO::AbstractTensorMap{A,S,2,6}, env::CTMRG3DOctant, obss; chi::Int = 24, tol = 1e-9, maxiter = 600) where {A,S}
    x = permutedims(env.a, (1, 3, 2, 5, 4))
    V, W = ℂ^size(x, 1), ℂ^size(x, 2)
    ψ = InfinitePEPS(TensorMap(x / norm(x), V ← W ⊗ W ⊗ W' ⊗ W'))
    n2, n3 = InfiniteSquareNetwork(ψ), InfiniteSquareNetwork(ψ, InfinitePEPO(bpeps_pepo_tensor(PEPO)))
    results = Tuple{Float64,Vector{Float64}}[]
    for (alg_type, χ) in ((C4vCTMRG, chi), (SimultaneousCTMRG, chi), (SimultaneousCTMRG, chi + 4), (C4vCTMRG, chi + 4))
        try
            alg = alg_type(; tol, maxiter, verbosity = 0)
            env2, = leading_boundary(bpeps_initial_environment(alg, n2, ℂ^χ), n2, alg)
            env3, = leading_boundary(bpeps_initial_environment(alg, n3, ℂ^χ), n3, alg)
            f = -log(abs(network_value(n3, env3) / network_value(n2, env2)))
            den = PEPSKit._contract_site((1, 1), n3, env3)
            push!(results, (f, [real(PEPSKit.contract_local_tensor((1, 1, 1), bpeps_pepo_tensor(PEPO, obs), n3, env3) / den) for obs in obss]))
        catch err
            @warn "boundary_free_energy: the 2D CTMRG ($alg_type, χ = $χ) failed" err
            continue
        end
        any(r -> abs(r[1] - results[end][1]) < 1e-7, results[1:end-1]) && return results[end]
    end
    return NaN, fill(NaN, length(obss))
end

# CTMRG3DOctant with face_projector = :fold and the exponent Ξ of the lowest f: we converge :lead_weighted first, start every Ξ of `exponents` from it, and then try the minimum
# of the parabola through the best Ξ and its two neighbours. Lead itself also competes (Ξ = NaN). Returns a list of (; Ξ, f, vals, env, iters, eps, timed_out), the best one first.
# vals: ⟨obs⟩ from the boundary PEPS (boundary_free_energy with chi_boundary). start and kwargs: see CTMRG3DOctant.
function fold_scan(PEPO::AbstractTensorMap{A,S,2,6}, obss, bpepsspace, envspace; exponents = [0.0, 0.15, 0.3, 0.6, 1.0], chi_boundary::Int = 24, max_seconds = Inf, kwargs...) where {A,S}
    t0 = time()
    left() = max(1.0, max_seconds - (time() - t0))
    results = Any[]
    function add!(Ξ, env, ϵs, timed_out)
        f, vals = boundary_free_energy(PEPO, env, obss; chi = chi_boundary)
        push!(results, (; Ξ, f, vals, env, iters = length(ϵs), eps = ϵs[end], timed_out))
        return f
    end
    run(Ξ, seconds; kw...) = MPSKit.expectation_value(PEPO, [], bpepsspace, envspace; ctm_alg = CTMRG3DOctant, return_env = true, max_seconds = seconds, kwargs..., kw...)
    _, lead, ϵs, timed_out = run(NaN, left() / 4; face_projector = :lead_weighted)
    add!(NaN, lead, ϵs, timed_out)
    nleft = length(exponents) + 1
    function fold!(Ξ)
        _, env, ϵs, timed_out = run(Ξ, left() / nleft; face_projector = :fold, fold_exponent = Ξ, env0 = lead)
        nleft = max(nleft - 1, 1)
        return add!(Ξ, env, ϵs, timed_out)
    end
    foreach(fold!, exponents)
    grid = sort([r for r in results if isfinite(r.Ξ) && isfinite(r.f)]; by = r -> r.Ξ)
    if length(grid) >= 3
        k = argmin([r.f for r in grid])
        if 1 < k < length(grid)
            (x1, x2, x3), (f1, f2, f3) = (r.Ξ for r in grid[k-1:k+1]), (r.f for r in grid[k-1:k+1])
            fold!(x2 - ((x2 - x1)^2 * (f2 - f3) - (x2 - x3)^2 * (f2 - f1)) / (2 * ((x2 - x1) * (f2 - f3) - (x2 - x3) * (f2 - f1))))
        end
    end
    return sort(results; by = r -> isfinite(r.f) ? r.f : Inf)
end
