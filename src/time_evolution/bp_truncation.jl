# Truncation of a 3D PEPO in the environment of belief propagation (BP), instead of only looking at the local tensors (NoEnvTruncation).
# A Gram matrix G = v·v† + weight·E of the half-network behind every bond decides which D directions we keep: v is the BP message of Tr(O), so of the network of the observables,
# and E the first-order response of this message to one local operator somewhere behind the bond.
# Two uses: truncate_bp(O, alg) truncates one PEPO, approximate_state((O, ΔO), alg) does one time step (the product first goes to Dmid with NoEnvTruncation).

struct BPEnvTruncation <: EnvTruncation
    trscheme::MatrixAlgebraKit.TruncationStrategy     # truncrank(D)
    D::Int
    Dmid::Int                                         # only for a time step
    tol::Float64
    maxiter::Int
    verbosity::Int
    rot_invariance::Union{Bool,Symbol}
    weight::Float64
end
BPEnvTruncation(D::Int; Dmid::Int = max(2D, D + 3), tol = 1.0e-7, maxiter::Int = 1000, verbosity::Int = 0, rot_invariance::Union{Bool,Symbol} = true, weight = 0.1) =
    BPEnvTruncation(truncrank(D), D, Dmid, tol, maxiter, verbosity, rot_invariance, weight)

# Σ_a x[..., a, ...]·M[a, b] on axis pos
function _apply_leg(x::AbstractArray, M::AbstractMatrix, pos::Int)
    others = [i for i in 1:ndims(x) if i != pos]
    y = transpose(M) * reshape(permutedims(x, (pos, others...)), size(x, pos), :)
    return permutedims(reshape(y, size(M, 2), size(x)[others]...), invperm((pos, others...)))
end

# Which legs (U, N, E, D, S, W) are equal by symmetry, for the values of rot_invariance (see approximate_state): the number of the first leg of every class
_leg_classes(rot) = rot === true ? (1, 1, 1, 1, 1, 1) : rot === :layer ? (1, 2, 2, 1, 2, 2) : rot === :axes ? (1, 2, 3, 1, 2, 3) : throw(ArgumentError("BPEnvTruncation needs a PEPO with rot_invariance = true, :layer or :axes, got $rot"))

# A with the legs of the PEPO not in `open` closed with the vectors v; leg k of the PEPO is axis off + k of A
function _close_legs(A::AbstractArray, v, off::Int, open)
    for k in 6:-1:1
        k in open && continue
        pos = off + k
        others = [i for i in 1:ndims(A) if i != pos]
        A = reshape(transpose(v[k]) * reshape(permutedims(A, (pos, others...)), size(A, pos), :), size(A)[others]...)
    end
    return A
end

# BP messages of Tr(O) from a random start (complex O: from the first basis vector, see bp_fixed_point): v[k] is the vector that leg k of the traced O is glued to (norm 1). Legs of one class get the same vector.
function _bp_trace_messages(o, classes; seed, tol, maxiter)
    rng = Random.Xoshiro(seed)
    r = [eltype(o) <: Complex ? [i == 1 ? one(eltype(o)) : zero(eltype(o)) for i in 1:n] : normalize(randn(rng, eltype(o), n)) for n in size(o)]
    v, ϵ, it = [r[c] for c in classes], Inf, 0
    while it < maxiter && ϵ > tol
        it += 1
        first_legs = Dict(c => (u = normalize(_close_legs(o, v, 0, (c,))); z = dot(v[c], u); abs(z) > 0 ? u * (conj(z) / abs(z)) : u) for c in unique(classes))
        new = [first_legs[c] for c in classes]
        ϵ = maximum(norm(new[k] - v[k]) for k in 1:6)
        v = new
    end
    return v, it, ϵ
end

# The Gram matrices G = v·v† + weight·E, averaged over the fixed points found (the two signs of the order parameter). E is the sum of δv·δv† over the changes δv
# of the message when one of the operators |p⟩⟨p'| acts on one site behind the bond, in first order: E_k = S_k + Σ_j M_kj·E_j·M_kj†, with S from the first site and
# M_kj = O with the other four legs closed, both without the direction of v itself.
function _bp_trace_grams(x, alg; rot)
    d, classes = size(x, 1), _leg_classes(rot)
    legs = unique(classes)
    o = dropdims(sum(x[i:i, i, :, :, :, :, :, :] for i in 1:d); dims = 1)
    found, its, ϵmax = Any[], 0, 0.0
    seeds = eltype(x) <: Complex ? 1 : 6
    for seed in 1:seeds
        # cheap iterations, and many of them are needed with a small symmetry-breaking field
        v, it, ϵ = _bp_trace_messages(o, classes; seed, tol = 1.0e-10, maxiter = 30_000)
        its += it
        ϵ > 1.0e-10 && !(seed == seeds && isempty(found)) && continue
        ϵmax = max(ϵmax, ϵ)
        all(1 - abs(dot(w[1], v[1])) > 1.0e-6 for w in found) && push!(found, v)
        length(found) == 2 && break
    end
    Gs = map(found) do v
        λ = Dict(c => norm(_close_legs(o, v, 0, (c,))) for c in legs)
        Q = Dict(c => I - v[c] * v[c]' for c in legs)
        S = Dict(c => (m = Q[c] * transpose(reshape(_close_legs(x, v, 2, (c,)), d^2, :)) / λ[c]; m * m') for c in legs)
        M = Dict((c, j) => (m = _close_legs(o, v, 0, (c, j)); Q[c] * (j < c ? transpose(m) : m) / λ[c]) for c in legs for j in 1:6 if j != c)
        E, ϵ, it = S, Inf, 0
        while it < alg.maxiter && ϵ > 1.0e-10
            it += 1
            new = Dict(c => S[c] + sum(M[(c, j)] * E[classes[j]] * M[(c, j)]' for j in 1:6 if j != c) for c in legs)
            ϵ = maximum(norm(new[c] - E[c]) for c in legs) / maximum(norm(new[c]) for c in legs)
            E = new
        end
        [(G = v[c] * v[c]' + alg.weight * E[c]; Matrix(G + G') / 2) for c in classes]
    end
    return [sum(G[k] for G in Gs) / length(Gs) for k in 1:6], its, ϵmax
end

# √G and its pseudo-inverse
function _sqrt_pinv(G)
    λ, V = eigen(Hermitian(Matrix(G)))
    λ = max.(λ, 0)
    cut = 1.0e-13 * maximum(λ)
    return V * Diagonal(sqrt.(λ)) * V', V * Diagonal([l > cut ? 1 / sqrt(l) : zero(l) for l in λ]) * V'
end

# The projector P (the same on leg k and on the opposite leg) that keeps D directions, and the discarded weight. With G = A², the bond in orthonormal bases is A·Aᵀ = U·S·V†,
# which is symmetric, so both sides get P = A⁻¹·U·√S (Takagi, as takagi_trunc).
function _bp_projector(G, D)
    A, Ainv = _sqrt_pinv(G)
    dec = svd(A * transpose(A))
    k = min(D, length(dec.S))
    S, U = Diagonal(sqrt.(dec.S[1:k])), dec.U[:, 1:k]
    disc = sum(abs2, dec.S[k+1:end]) / sum(abs2, dec.S)
    Z = U' * conj(dec.V[:, 1:k])
    eltype(Z) <: Real || (U = U * (cis(0.5) * sqrt(cis(-1.0) * Z)))
    return Ainv * U * S, disc
end

# O with every leg truncated to D (rot_invariance as in approximate_state: one projector per class of equal legs, so O keeps its symmetry). Returns (O, discarded weight, BP iterations).
function truncate_bp(O::AbstractTensorMap{E,S,2,6}, alg::BPEnvTruncation; rot_invariance::Union{Bool,Symbol} = alg.rot_invariance) where {E,S}
    sectortype(O) == Trivial || throw(ArgumentError("BPEnvTruncation works on tensors without symmetry sectors; use NoEnvTruncation"))
    x = convert(Array, O)
    all(<=(alg.D), size(x)[3:8]) && return O, 0.0, 0
    n0 = norm(x)
    x /= n0
    Gs, its, ϵ = _bp_trace_grams(x, alg; rot = rot_invariance)
    ϵ > alg.tol && @warn "BPEnvTruncation: BP not converged after $its iterations (ϵ = $ϵ)"
    disc = 0.0
    for k in 1:3
        # the leg k of a site and the opposite leg of its neighbour
        P, d = _bp_projector(transpose(Gs[k]), alg.D)
        x = _apply_leg(_apply_leg(x, P, k + 2), P, BP_OPP[k] + 2)
        disc = max(disc, d)
    end
    legs = [isdual(domain(O)[k]) ? ComplexSpace(size(x, k + 2))' : ComplexSpace(size(x, k + 2)) for k in 1:6]
    return TensorMap(n0 * x, codomain(O) ← ⊗(legs...)), disc, its
end

function approximate_state(A::Tuple{AbstractTensorMap{E1,S,2,6},AbstractTensorMap{E2,S,2,6}}, alg::BPEnvTruncation; rot_invariance::Union{Bool,Symbol} = alg.rot_invariance) where {E1,E2,S<:ElementarySpace}
    Omid, _ = approximate_state(A, NoEnvTruncation(truncrank(alg.Dmid)); rot_invariance)
    O, disc, its = @timeit to "BP truncation" truncate_bp(Omid, alg; rot_invariance)
    alg.verbosity > 1 && @info "approximate_state (BP): $its BP iterations, discarded weight $disc"
    return O, disc
end
