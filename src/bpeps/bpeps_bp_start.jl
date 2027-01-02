# The BP start of the boundary PEPS: O with its UP leg closed by the BP message, so the boundary PEPS after one layer. It is the same tensor as the face of the BP start of CTMRG3D.
# We only use plain arrays here, because the vbPEPS with BetterPEPSKit, which cannot load this package, includes this file too.

# χpeps > D_CE: the new directions of the virtual legs get Gaussian noise of relative size BP_START_NOISE (with too little noise the optimization can stop at
# the best state with bond D_CE, because the gradient in the new directions is almost zero); χpeps < D_CE: we keep the χpeps largest directions of every bond.
const BP_START_NOISE = 0.1
const BP_START_SEED = 1
const BP_MAXITER = 10_000
const BP_TOL = 1.0e-12

# BP on the plain array o[U, N, E, D, S, W] (bosonic, no symmetry sectors), as bp_fixed_point of ctmrg3D/belief_propagation3D.jl:
# random start (seed 1) or the first basis vector (init = :first), every message normalised and with the sign (phase) of the previous one. Returns the six messages.
function bp_messages(o; init = :random, maxiter = BP_MAXITER, tol = BP_TOL)
    opp = (4, 5, 6, 1, 2, 3)
    function contract_except(μs, f)
        others = Tuple(j for j in 1:6 if j != f)
        return reshape(permutedims(o, (f, others...)), size(o, f), :) * reduce(kron, (μs[j] for j in reverse(others)))
    end
    rng = Random.Xoshiro(1)
    μs = [(v = init === :first ? eltype(o).(1:size(o, k) .== 1) : randn(rng, eltype(o), size(o, k)); v / norm(v)) for k in 1:6]
    for _ in 1:maxiter
        new = map(1:6) do k
            μ = contract_except(μs, opp[k])
            μ /= norm(μ)
            s = dot(μs[k], μ)
            abs(s) > 0 ? μ * (conj(s) / abs(s)) : μ
        end
        ϵ = maximum(norm(new[k] - μs[k]) for k in 1:6)
        μs = new
        ϵ < tol && break
    end
    return μs
end

# ψ[p, N, E, S, W] with the bond of axis k (1 = N-S, 2 = E-W) cut to its χ largest directions: the top eigenvectors Q of the sum of the Gram matrices of both ends
function cut_start_bond(ψ, k, χ)
    n, s = k + 1, k + 3
    size(ψ, n) <= χ && return ψ
    first_leg(leg) = (leg, (j for j in 1:5 if j != leg)...)
    unfold(leg) = reshape(permutedims(ψ, first_leg(leg)), size(ψ, leg), :)
    X, Y = unfold(n), unfold(s)
    Q = eigen(Hermitian(conj(X * X') + Y * Y')).vectors[:, (end - χ + 1):end]
    # the bond is Σ_i ψ[.. i on N ..] ψ[.. i on S ..], so Q on one end and conj(Q) on the other end give the projector Q Q†
    function apply(ψ, leg, M)
        rest = [size(ψ, j) for j in 1:5 if j != leg]
        x = reshape(transpose(M) * reshape(permutedims(ψ, first_leg(leg)), size(ψ, leg), :), χ, rest...)
        return permutedims(x, invperm(collect(first_leg(leg))))
    end
    return apply(apply(ψ, n, Q), s, conj(Q))
end

# o = the array of the 2D tensor O with the legs (DOWN, UP, N, E, S, W). Returns the array of the start state ψ[p, N, E, S, W] with bond dimension χ, p on the DOWN leg (to the next layer);
# seed: of the noise; message: another vector instead of the BP message
function bp_start_array(o, χ; init = :random, seed = BP_START_SEED, message = nothing)
    o = permutedims(o, (2, 3, 4, 1, 5, 6))                     # [U, N, E, D, S, W]
    μ = message === nothing ? bp_messages(o; init)[1] : message
    # DOWN is the leg to the next layer: [D, N, E, S, W]
    ψ = dropdims(sum(reshape(μ, :, 1, 1, 1, 1, 1) .* o; dims = 1); dims = 1)
    ψ = permutedims(ψ, (3, 1, 2, 4, 5))
    ψ = cut_start_bond(cut_start_bond(ψ, 1, χ), 2, χ)
    arr = BP_START_NOISE * maximum(abs, ψ) .* randn(Random.Xoshiro(seed), eltype(ψ), (size(ψ, 1), χ, χ, χ, χ))
    arr[map(n -> 1:n, size(ψ))...] = ψ                         # noise only in the directions that ψ does not fill
    return arr / norm(arr)
end
