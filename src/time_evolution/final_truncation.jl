# Imaginary time evolution of a real cube-symmetric 3D PEPO in which every cut uses the environment of the final β. The observables at β are those of Tr(ρ(β - t)·ρ(t)), so the cut of ρ(t) must keep
# the directions that are important in this network, and not those of Tr(ρ(t)). We take ρ(β - t) from a first evolution with the cut of BPEnvTruncation at every step, which is the same for all β,
# and use BP for the two layers, with the smallest loops around the bond as a correction.

struct FinalEnvTruncation <: EnvTruncation
    D::Int
    flip::Matrix                                      # the rotation of the physical legs that changes the sign of the order parameter
    weight::Float64                                   # of the uniform response (BPEnvTruncation): the first evolution, the last cut and the steps in which ρ(β - t) is still too small
    loops::Bool                                       # the squares of 4 sites through the bond
    tol::Float64
    maxiter::Int
end
FinalEnvTruncation(D::Int; flip, weight = 1.0e-4, loops = true, tol = 1.0e-6, maxiter::Int = 5000) = FinalEnvTruncation(D, flip, weight, loops, tol, maxiter)

const FINAL_UNIFORM = 1.0e-2                          # part of the uniform G in the steps in which ρ(β - t) has less than D directions

_cut_all_legs(x, P) = foldl((y, k) -> _apply_leg(y, P, k), 8:-1:3; init = x)
_same_sign(G, s) = [s[a] == s[b] ? G[a, b] : zero(G[a, b]) for a in axes(G, 1), b in axes(G, 2)]
# the signs of the new directions after a cut with P, which does not mix even and odd directions
_signs_after(P, s) = [sum(abs2, P[s.>0, c]) >= sum(abs2, P[s.<0, c]) ? 1.0 : -1.0 for c in axes(P, 2)]

# The bond matrix of the cut with the uniform response (trace 1)
function _uniform_bond_matrix(x, alg)
    Gs, its, ϵ = _bp_uniform_grams(x, BPEnvTruncation(alg.D; alg.weight, alg.flip); rot = true)
    ϵ > 1.0e-7 && @warn "FinalEnvTruncation: BP not converged after $its iterations (ϵ = $ϵ)"
    return Gs[1] / tr(Gs[1])
end

# The D directions with the largest eigenvalues (absolute value) of the bond matrix G
function _final_projector(G, D, s)
    P, λ = zeros(size(G, 1), 0), Float64[]
    for idx in (findall(>(0), s), findall(<(0), s))
        dec = eigen(Symmetric(G[idx, idx]))
        V = zeros(size(G, 1), length(idx))
        V[idx, :] = dec.vectors
        P, λ = hcat(P, V), vcat(λ, dec.values)
    end
    return P[:, sortperm(abs.(λ); rev = true)[1:min(D, end)]]
end

# The BP message M[a, b] of Tr(R·x) from the start M: a is the leg of x, b that of R. Far from the fixed point we only iterate, because with the extrapolation (Anderson) of the last iterations we could
# end in the solution without order, which is not stable. A start without knowledge of the solution (first = true) always iterates.
function _two_layer_message(x, R, M, alg; first = false)
    n, q = size(M)
    r = reshape(permutedims(R, (2, 1, 4, 5, 6, 7, 8, 3)), :, q)
    tol, ϵ, it = first ? 1.0e-3 * alg.tol : alg.tol, Inf, 0
    Ms, δs = Vector{Float64}[], Vector{Float64}[]
    while ϵ > tol && it < alg.maxiter
        it += 1
        y = foldl((y, k) -> _apply_leg(y, M, k), 8:-1:4; init = x)
        new = reshape(permutedims(reshape(y, size(x, 1)^2, n, :), (2, 1, 3)), n, :) * r
        new /= norm(new) * (dot(new, M) < 0 ? -1 : 1)
        ϵ = norm(new - M)
        if first || ϵ > 1.0e-3
            empty!(Ms), empty!(δs)
        else
            push!(Ms, vec(new)), push!(δs, vec(new - M))
            length(Ms) > 6 && (popfirst!(Ms), popfirst!(δs))
        end
        M = new
        if length(Ms) > 2 && ϵ > tol
            Δδ, ΔM = reduce(hcat, δs[1:end-1]) .- δs[end], reduce(hcat, Ms[1:end-1]) .- Ms[end]
            step = ΔM * (pinv(Δδ; rtol = 1.0e-8) * δs[end])
            norm(step) < 0.5 && (M = reshape(normalize(Ms[end] - step), n, q))
        end
    end
    ϵ > tol && @warn "FinalEnvTruncation: the BP message of the two layers is not converged after $it iterations (ϵ = $ϵ)"
    return M, it
end

# The correction of the bond matrix by the 4 squares through the bond: 4 sites in a loop with the BP messages around it. T is one site with two neighbouring legs open, without the direction of the message.
function _loop_bond_matrix(x, R, M)
    (n, q), d2 = size(M), size(x, 1)^2
    y = reshape(foldl((y, k) -> _apply_leg(y, M, k), 8:-1:5; init = x), d2, n^2, q^4)
    r = reshape(permutedims(reshape(permutedims(R, (2, 1, 3, 4, 5, 6, 7, 8)), d2, q^2, q^4), (1, 3, 2)), :, q^2)
    T = reshape(permutedims(y, (2, 1, 3)), n^2, :) * r
    T = reshape(permutedims(reshape(T, n, n, q, q), (1, 3, 2, 4)), n * q, n * q)
    v = normalize(vec(M))
    λ, Q = dot(v, T * v), I - v * v'
    E = reshape(4 * (Q * Symmetric(T + T') * Q / 2λ)^4, n, q, n, q)
    return sum(E[:, b, :, b] for b in 1:q)
end

# The first evolution: ρ(k·Δβ) and the projector of step k for k = 1, …, n, from the PEPO layer of one time step
function _first_evolution(layer, n, alg)
    L = convert(Array, layer)
    s1 = _final_signs(L, alg)
    O, s = ones(1, 1), [1.0]
    Os, Ps, seconds, t0 = Array{Float64,8}[], Matrix{Float64}[], Float64[], time()
    for k in 1:n
        x, s = k == 1 ? L : _stack_pepos(O, L), kron(s, s1)
        x /= norm(x)
        P = size(x, 3) <= alg.D ? Matrix(1.0I, size(x, 3), size(x, 3)) : first(_bp_projector(_uniform_bond_matrix(x, alg), alg.D, s))
        O, s = _cut_all_legs(x, P), _signs_after(P, s)
        O /= norm(O)
        push!(Os, O), push!(Ps, P), push!(seconds, time() - t0)
    end
    return (; Os, Ps, seconds)
end
function _final_signs(L, alg)
    signs = _leg_signs(L, alg.flip, _leg_classes(true))
    signs === nothing && throw(ArgumentError("FinalEnvTruncation: the directions of the legs are not even or odd under flip"))
    return signs[1]
end

# The second evolution to one β = (rest of the first step) + n·Δβ: O0 is the PEPO of the rest (nothing: β is a multiple of Δβ), layer that of Δβ. After step k the evolution still has n - k steps to go.
function _second_evolution(O0, layer, n, run, alg)
    L = convert(Array, layer)
    s1 = _final_signs(L, alg)
    O, s = O0 === nothing ? (nothing, [1.0]) : (convert(Array, O0), _final_signs(convert(Array, O0), alg))
    M, its = nothing, 0
    for k in 1:n
        x, s = O === nothing ? L : _stack_pepos(O, L), kron(s, s1)
        x /= norm(x)
        N = size(x, 3)
        if N <= alg.D
            O = x
            continue
        end
        if k < n
            R = run.Os[n-k]
            q = size(R, 3)
            if M === nothing
                start = 0.05 * randn(Random.Xoshiro(1), N, q)
                start[1, 1] += 1
            else
                # ρ(β - t) had one layer more in the previous step: its projector gives that layer back, and now it belongs to ρ(t)
                start = reshape(permutedims(reshape(M * pinv(run.Ps[n-k+1]), size(M, 1), length(s1), q), (2, 1, 3)), N, q)
            end
            M, it = _two_layer_message(x, R, normalize(start), alg; first = M === nothing)
            its += it
            G = M * M'
            alg.loops && (G += _loop_bond_matrix(x, R, M))
            q < alg.D && (G = G / tr(G) + FINAL_UNIFORM * _uniform_bond_matrix(x, alg))
        else
            G = _uniform_bond_matrix(x, alg)
        end
        P = _final_projector(_same_sign(G, s), alg.D, s)
        k < n && (M = transpose(P) * M)
        O, s = _cut_all_legs(x, P), _signs_after(P, s)
        O /= norm(O)
    end
    return O, its
end

# The PEPOs at all betas. layer(dβ) is the PEPO of one time step, of small bond dimension because every step takes the exact product with it. A β that is not a multiple of dbeta starts with the smaller step.
# seconds gets the time of every β: the first evolution up to this β and its own second evolution.
function evolve_final(layer, betas, dbeta, alg::FinalEnvTruncation; seconds = Float64[])
    steps = [(n = floor(Int, β / dbeta + 1.0e-6); (n, β - n * dbeta)) for β in betas]
    L = layer(dbeta)
    run = _first_evolution(L, maximum(first, steps), alg)
    return map(steps) do (n, rest)
        t0 = time()
        O, _ = _second_evolution(rest > 1.0e-9 ? layer(rest) : nothing, L, n, run, alg)
        push!(seconds, time() - t0 + run.seconds[n])
        legs = [isdual(domain(L)[k]) ? ComplexSpace(size(O, k + 2))' : ComplexSpace(size(O, k + 2)) for k in 1:6]
        TensorMap(O, codomain(L) ← ⊗(legs...))
    end
end
