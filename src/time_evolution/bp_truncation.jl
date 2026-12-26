# Truncation of a 3D PEPO in the environment of belief propagation (BP), instead of only looking at the local tensors (NoEnvTruncation).
# A Gram matrix G = v·v† + weight·E of the half-network behind every bond decides which D directions we keep: v is the BP message of Tr(O), so of the network of the observables,
# and E the first-order response of this message to one local operator somewhere behind the bond.
# With alg.flip, F takes the place of E: the response to the same operator on all sites (_bp_uniform_grams).
# Two uses: truncate_bp(O, alg) truncates one PEPO, approximate_state((O, ΔO), alg) does one time step (the product first goes to Dmid with NoEnvTruncation, or with Dmid = 0 we take the exact product).

struct BPEnvTruncation <: EnvTruncation
    trscheme::MatrixAlgebraKit.TruncationStrategy     # truncrank(D)
    D::Int
    Dmid::Int                                         # only for a time step; 0: no truncation before the one with BP
    tol::Float64
    maxiter::Int
    verbosity::Int
    rot_invariance::Union{Bool,Symbol}
    weight::Float64
    flip::Union{Nothing,Matrix}                       # a matrix: the cut with the uniform response (_bp_uniform_grams)
end
BPEnvTruncation(D::Int; Dmid::Int = max(2D, D + 3), tol = 1.0e-7, maxiter::Int = 1000, verbosity::Int = 0, rot_invariance::Union{Bool,Symbol} = true, weight = 0.1, flip = nothing) =
    BPEnvTruncation(truncrank(D), D, Dmid, tol, maxiter, verbosity, rot_invariance, weight, flip)

# Σ_a x[..., a, ...]·M[a, b] on axis pos
function _apply_leg(x::AbstractArray, M::AbstractMatrix, pos::Int)
    sz, n = size(x), size(M, 2)
    before, after = prod(sz[1:pos-1]), prod(sz[pos+1:end])
    X = reshape(x, before, sz[pos], after)
    y = similar(x, promote_type(eltype(x), eltype(M)), before, n, after)
    for j in 1:after
        @views mul!(y[:, :, j], X[:, :, j], M)
    end
    return reshape(y, sz[1:pos-1]..., n, sz[pos+1:end]...)
end

# Which legs (U, N, E, D, S, W) are equal by symmetry, for the values of rot_invariance (see approximate_state): the number of the first leg of every class
_leg_classes(rot) = rot === true ? (1, 1, 1, 1, 1, 1) : rot === :layer ? (1, 2, 2, 1, 2, 2) : rot === :axes ? (1, 2, 3, 1, 2, 3) : throw(ArgumentError("BPEnvTruncation needs a PEPO with rot_invariance = true, :layer or :axes, got $rot"))

# A with the legs of the PEPO not in `open` closed with the vectors v; leg k of the PEPO is axis off + k of A
function _close_legs(A::AbstractArray, v, off::Int, open)
    for k in 6:-1:1
        k in open && continue
        A = dropdims(_apply_leg(A, reshape(v[k], :, 1), off + k); dims = off + k)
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
    return [sum(G[k] for G in Gs) / length(Gs) for k in 1:6], its, ϵmax, nothing
end

# The matrix W of every class of legs with U·x·U† = x with W on the six legs, for a symmetry U of the Hamiltonian that acts on the physical legs. We get it from the elements of x with
# at most two legs away from the leading value: with one leg W follows from a linear equation, and with two opposite legs we repeat this until all D directions are known.
function _leg_symmetry(x, U, classes)
    d2 = size(x, 1)^2
    xU = reshape(kron(conj(U), U) * reshape(x, d2, :), size(x))
    W = Dict{Int,Matrix{eltype(x)}}()
    for c in unique(classes)
        opp = BP_OPP[c]
        idx = ntuple(k -> k <= 2 || k - 2 == c || k - 2 == opp ? Colon() : 1, 8)
        unfold(y) = reshape(permutedims(y[idx...], c < opp ? (3, 1, 2, 4) : (4, 1, 2, 3)), size(x, c + 2), :)
        X, XU = unfold(x), unfold(xU)
        w = XU[:, 1:d2] * pinv(X[:, 1:d2]; rtol = 1.0e-8)
        for _ in 1:300
            Y = reshape(reshape(X, size(X, 1) * d2, :) * transpose(w), size(X, 1), :)
            new = XU * pinv(Y; rtol = 1.0e-7)
            done = norm(new - w) < 1.0e-11
            w = new
            done && break
        end
        W[c] = w
    end
    y = x
    for k in 1:6
        y = _apply_leg(y, transpose(W[classes[k]]), k + 2)
    end
    return W, norm(y - xU) / norm(x)
end

# W of _leg_symmetry if every direction of a leg is even or odd under U (the Ising models): then W is diagonal with ±1, also for directions with a very small weight, where the equations of _leg_symmetry
# are too inaccurate. We read the sign from the elements with only this leg away from the leading value. nothing if this is not a symmetry of x.
function _leg_signs(x, U, classes; tol = 1.0e-6)
    xU = reshape(kron(conj(U), U) * reshape(x, size(x, 1)^2, :), size(x))
    slice(y, c, a) = y[ntuple(k -> k <= 2 ? Colon() : k - 2 == c ? a : 1, 8)...]
    signs = Dict(c => [real(dot(slice(x, c, a), slice(xU, c, a))) < 0 ? -1.0 : 1.0 for a in axes(x, c + 2)] for c in unique(classes))
    σ = kron((signs[c] for c in reverse(classes))...)          # the product of the signs of the six legs
    return norm(reshape(x, size(x, 1)^2, :) .* transpose(σ) - reshape(xU, size(x, 1)^2, :)) < tol * norm(x) ? signs : nothing
end

# The Gram matrices G = v·v† + weight·F with F the response of the message v to the same operator on all sites (E: on one site): F = Σ_n Tⁿ·S·T†ⁿ, with T the change of v after one BP iteration
# when all messages change. The norm that F defines gets smaller in every iteration, so v stays a stable fixed point after the cut; with E this is not guaranteed (it fails for the complex PEPOs).
# G is averaged over the two signs of the order parameter: the second one is v rotated with the symmetry alg.flip (a rotation of the physical legs), so also with a small field one BP run is enough.
function _bp_uniform_grams(x, alg; rot)
    d, classes = size(x, 1), _leg_classes(rot)
    legs = unique(classes)
    o = dropdims(sum(x[i:i, i, :, :, :, :, :, :] for i in 1:d); dims = 1)
    v, its, ϵ = _bp_trace_messages(o, classes; seed = 1, tol = 1.0e-10, maxiter = 60_000)
    # one long vector with the changes of the messages of all classes
    off = cumsum([0; [length(v[c]) for c in legs]])
    part = Dict(c => (off[i] + 1):off[i+1] for (i, c) in enumerate(legs))
    Q = Dict(c => I - v[c] * v[c]' for c in legs)
    s, T = zeros(eltype(x), off[end], d^2), zeros(eltype(x), off[end], off[end])
    for c in legs
        λ = norm(_close_legs(o, v, 0, (c,)))
        s[part[c], :] = Q[c] * transpose(reshape(_close_legs(x, v, 2, (c,)), d^2, :)) / λ
        for j in 1:6
            j == c && continue
            m = _close_legs(o, v, 0, (c, j))
            T[part[c], part[classes[j]]] += Q[c] * (j < c ? transpose(m) : m) * Q[classes[j]] / λ
        end
    end
    # the sum over n: every round doubles the number of terms
    F = s * s'
    for _ in 1:40
        ΔF = T * F * T'
        F, T = F + ΔF, T * T
        norm(ΔF) < 1.0e-13 * norm(F) && break
    end
    signs = _leg_signs(x, alg.flip, classes)
    if signs === nothing
        W, res = _leg_symmetry(x, alg.flip, classes)
        res > 0.1 && @warn "BPEnvTruncation: alg.flip is not a symmetry of the PEPO (relative difference $res)"
    else
        W = Dict(c => Matrix(Diagonal(signs[c])) for c in legs)
    end
    G = Dict(c => (g = v[c] * v[c]' + alg.weight * F[part[c], part[c]]; g = g + W[c] * g * W[c]'; Matrix(g + g') / 4) for c in legs)
    return [G[c] for c in classes], its, ϵ, signs === nothing ? nothing : [signs[c] for c in classes]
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
    return Ainv * U * S, disc, dec.S
end

# The same with the even and the odd directions apart (signs of _leg_signs), so that also every new direction is exactly even or odd
_bp_projector(G, D, ::Nothing) = _bp_projector(G, D)
function _bp_projector(G, D, signs)
    P, S, total = zeros(eltype(G), size(G, 1), 0), Float64[], 0.0
    for idx in (findall(>(0), signs), findall(<(0), signs))
        isempty(idx) && continue
        p, _, σ = _bp_projector(G[idx, idx], D)
        q = zeros(eltype(p), size(G, 1), size(p, 2))
        q[idx, :] = p
        P, S, total = hcat(P, q), vcat(S, σ[axes(p, 2)]), total + sum(abs2, σ)
    end
    keep = sortperm(S; rev = true)[1:min(D, length(S))]
    return P[:, keep], max(0.0, 1 - sum(abs2, S[keep]) / total), S[keep]
end

# O with every leg truncated to D (rot_invariance as in approximate_state: one projector per class of equal legs, so O keeps its symmetry). Returns (O, discarded weight, BP iterations).
function truncate_bp(O::AbstractTensorMap{E,S,2,6}, alg::BPEnvTruncation; rot_invariance::Union{Bool,Symbol} = alg.rot_invariance) where {E,S}
    sectortype(O) == Trivial || throw(ArgumentError("BPEnvTruncation works on tensors without symmetry sectors; use NoEnvTruncation"))
    x = convert(Array, O)
    all(<=(alg.D), size(x)[3:8]) && return O, 0.0, 0
    n0 = norm(x)
    x /= n0
    Gs, its, ϵ, signs = (alg.flip === nothing ? _bp_trace_grams : _bp_uniform_grams)(x, alg; rot = rot_invariance)
    ϵ > alg.tol && @warn "BPEnvTruncation: BP not converged after $its iterations (ϵ = $ϵ)"
    disc = 0.0
    for k in 1:3
        # the leg k of a site and the opposite leg of its neighbour
        P, d = _bp_projector(transpose(Gs[k]), alg.D, signs === nothing ? nothing : signs[k])
        x = _apply_leg(_apply_leg(x, P, k + 2), P, BP_OPP[k] + 2)
        disc = max(disc, d)
    end
    legs = [isdual(domain(O)[k]) ? ComplexSpace(size(x, k + 2))' : ComplexSpace(size(x, k + 2)) for k in 1:6]
    return TensorMap(n0 * x, codomain(O) ← ⊗(legs...)), disc, its
end

# The product ΔO·O of A = (O, ΔO) without truncation: every leg gets the dimension of O times that of ΔO
function exact_product((O, ΔO)::Tuple{AbstractTensorMap{E1,S,2,6},AbstractTensorMap{E2,S,2,6}}) where {E1,E2,S<:ElementarySpace}
    x, y = convert(Array, O), convert(Array, ΔO)
    z = _stack_pepos(x, y)
    legs = [isdual(domain(O)[k]) ? ComplexSpace(size(z, k + 2))' : ComplexSpace(size(z, k + 2)) for k in 1:6]
    return TensorMap(z, codomain(O) ← ⊗(legs...))
end
# The same for the arrays x of O and y of ΔO: leg k of the product is (leg k of y, leg k of x)
function _stack_pepos(x, y)
    d, nx, ny = size(x, 1), size(x)[3:8], size(y)[3:8]
    A = reshape(permutedims(y, (1, 3, 4, 5, 6, 7, 8, 2)), :, d) * reshape(x, d, :)
    A = permutedims(reshape(A, d, prod(ny), d, prod(nx)), (1, 3, 2, 4))
    z = similar(A, d, d, (nx .* ny)...)
    # 1 + Σ_k (b_k - 1) strides[k] is the place of the legs b in z
    strides = cumprod((1, (nx.*ny)[1:5]...))
    place(b) = sum((Tuple(b) .- 1) .* strides)
    ys, xs = [place(b) for b in CartesianIndices(ny)], [sum((Tuple(b) .- 1) .* ny .* strides) for b in CartesianIndices(nx)]
    @inbounds for j in eachindex(xs), i in eachindex(ys)
        q = d^2 * (xs[j] + ys[i])
        for p in 1:d^2
            z[q+p] = A[p+d^2*((i-1)+length(ys)*(j-1))]
        end
    end
    return z
end

function approximate_state(A::Tuple{AbstractTensorMap{E1,S,2,6},AbstractTensorMap{E2,S,2,6}}, alg::BPEnvTruncation; rot_invariance::Union{Bool,Symbol} = alg.rot_invariance) where {E1,E2,S<:ElementarySpace}
    Omid = alg.Dmid == 0 ? exact_product(A) : first(approximate_state(A, NoEnvTruncation(truncrank(alg.Dmid)); rot_invariance))
    O, disc, its = @timeit to "BP truncation" truncate_bp(Omid, alg; rot_invariance)
    alg.verbosity > 1 && @info "approximate_state (BP): $its BP iterations, discarded weight $disc"
    return O, disc
end
