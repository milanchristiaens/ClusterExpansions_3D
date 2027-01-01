# The projectors of CTMRG3DOctant from the whole cube of eight enlarged octants (corner_projector = :full, face_projector = :full) instead of from one octant.
# Cutting one corner bond F of this cube gives the density matrix ρ_F of Nishino and Okunishi, the exact environment of that bond in the (2,2,2) cube.
# We never build the F⁴ tensor: with the wedge W̃ (two octants glued on one face) the cube is the trace of W̃W̃ᵀW̃W̃ᵀ, so its leading singular vectors are enough.
# These projectors keep the states with the largest weight in the partition function of the cube, mostly fluctuations of far layers, and end at the BP value.

const FULL_CTOL = 1.0e-4       # directions of F whose singular value in the octant is below FULL_CTOL · the largest one are left out (weight FULL_CTOL²)
const FULL_BLOCK = 64          # number of singular vectors of W̃ in the first step; later steps keep the ones with a weight above FULL_RTOL
const FULL_RTOL = 1.0e-9
const FULL_TOL = 1.0e-7        # the sweeps stop when the weights σ⁴ change less than this (relative)
const FULL_MAXSWEEPS = 12

# The enlarged octant Q in the basis U of its own numerically nonzero directions: Q ≈ G·(U ⊗ U ⊗ U), G of size r³
function _full_compressed_octant(e, a, o, B, M)
    ev = eigen(_octant_rho_dense(M, e, a, o))
    keep = [i for i in length(ev.values):-1:1 if ev.values[i] > FULL_CTOL^2 * ev.values[end]]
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
# Also returns the right vectors with a weight above FULL_RTOL (the start of the next step).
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
    return Symmetric((ρ + transpose(ρ)) / (2 * tr(ρ))), Y[:, 1:min(length(σ), count(>(FULL_RTOL), w) + 6)]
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

# One step of CTMRG3DOctant with corner_projector = :full and/or face_projector = :full
function _full_ctmrgstep(env::CTMRG3DOctant, χn, pn)
    e, a, o = env.e, env.a, env.o
    χ, p, D = size(e, 1), size(e, 3), size(o, 1)
    kw = (; window = env.trunc_window, rtol = env.trunc_rtol, env.verbosity)
    B = @timeit to "octant: B = C·E·E·A" _octant_B(env.c, e, a)
    M = @timeit to "octant: M = B·Bᵀ" _octant_M(B)
    G, U = @timeit to "full: compressed octant" _full_compressed_octant(e, a, o, B, M)
    V0 = nothing
    if env.full_state !== nothing && size(env.full_state[1], 1) == size(U, 1)      # the vectors of the last step in the new basis U
        A = transpose(U) * env.full_state[1]
        V0 = reduce(hcat, [vec(A * reshape(v, size(A, 2), :) * transpose(A)) for v in eachcol(env.full_state[2])])
    end
    ρ, Y = @timeit to "full: ρ_F of the cube" _full_rho(G; V0)
    env.full_state = (U, Y)
    G1 = reshape(G, size(G, 1), :)
    Pc = _top_projector(env.corner_projector === :full ? ρ : Symmetric(G1 * transpose(G1)), χn; kw...)
    Pc = U * Pc
    WP = @timeit to "octant: Qᵀ·P_c (for C')" _octant_QtV(Pc, B, e, a, o)
    Pf = if env.face_projector === :full
        _top_projector(_full_face_rho(ρ, U, χ, p, D), pn; kw...)
    else
        _octant_face_projector_edge(e, a, o, Pc, WP, pn; weighted = env.face_projector !== :unweighted, lead = env.face_projector === :lead_weighted, kw...)
    end
    @timeit to "octant: new C, E, A" _octant_renormalize(env, Pc, Pf, WP)
    return corner_spectrum(env)
end
