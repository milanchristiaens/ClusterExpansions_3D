# The ring of four tensors of a loop of four sites, with a second-order method (Levenberg-Marquardt) on plain arrays, for spaces without symmetry sectors.
# In every step we linearize the ring in all four tensors at once and solve the least squares problem, so it converges to rounding errors when the ring can be exact.
# For a spin 1/2 on every site this needs bond dimension 5: the operator has 4⁴ = 256 elements, and a ring with bond dimension 4 has only 193 free directions.

using LinearAlgebra: svd, I
import Random

# G[k][a, left, right]: the four tensors around the ring
_ring(G) = (X = reshape(reshape(permutedims(G[1], (2, 1, 3)), :, size(G[1], 3)) * reshape(permutedims(G[2], (2, 1, 3)), size(G[2], 2), :), size(G[1], 2), :, size(G[2], 3));
            Y = reshape(reshape(permutedims(G[3], (2, 1, 3)), :, size(G[3], 3)) * reshape(permutedims(G[4], (2, 1, 3)), size(G[4], 2), :), size(G[3], 2), :, size(G[4], 3));
            # X[l, a₁a₂, m] Y[m, a₃a₄, l]
            reshape(reshape(permutedims(X, (2, 1, 3)), size(X, 2), :) * transpose(reshape(permutedims(Y, (2, 3, 1)), size(Y, 2), :)), ntuple(k -> size(G[k], 1), 4)))

# the derivative of the ring to the elements of G[k]: [the four physical indices; the elements of G[k]]
function _ring_derivative(G, k)
    A, B, C = G[mod1(k + 1, 4)], G[mod1(k + 2, 4)], G[mod1(k + 3, 4)]
    d, l, r = size(G[k])
    # the three others: [b, c, d; right of G[k], left of G[k]]
    X = reshape(permutedims(A, (1, 2, 3)), :, size(A, 3)) * reshape(permutedims(B, (2, 1, 3)), size(B, 2), :)
    X = permutedims(reshape(X, size(A, 1), size(A, 2), size(B, 1), size(B, 3)), (1, 3, 2, 4))
    X = reshape(X, :, size(B, 3)) * reshape(permutedims(C, (2, 1, 3)), size(C, 2), :)
    X = permutedims(reshape(X, size(A, 1), size(B, 1), size(A, 2), size(C, 1), size(C, 3)), (1, 2, 4, 5, 3))
    rest = size(A, 1) * size(B, 1) * size(C, 1)
    J = kron(reshape(X, rest, l * r), Matrix{eltype(X)}(I, d, d))                      # [(a, b, c, d); (a, left, right)]
    J = reshape(J, d, size(A, 1), size(B, 1), size(C, 1), :)
    place = ntuple(j -> mod(j - k, 4) + 1, 4)
    return reshape(permutedims(J, (place..., 5)), :, d * l * r)
end

# The best of a few random starts: (the four tensors, the relative error)
function fit_ring(R::AbstractArray{T,4}, D::Int; starts = 5, maxiter = 300, tol = 1.0e-13) where {T}
    rng = Random.Xoshiro(1)
    scale = norm(R)
    target = vec(R) ./ scale
    best, error = nothing, Inf
    for _ in 1:starts
        G = [0.4 .* randn(rng, T, size(R, k), D, D) for k in 1:4]
        λ, f = 1.0e-2, vec(_ring(G)) .- target
        for _ in 1:maxiter
            F = svd(reduce(hcat, [_ring_derivative(G, k) for k in 1:4]))
            g = F.U' * f
            accepted = false
            for _ in 1:12
                step = -(F.V * (F.S ./ (F.S .^ 2 .+ λ) .* g))
                n = length(G[1])                                    # all four tensors have the same size
                new = [G[k] .+ reshape(step[((k - 1) * n + 1):(k * n)], size(G[k])) for k in 1:4]
                fnew = vec(_ring(new)) .- target
                if norm(fnew) < norm(f)
                    accepted, converged = true, norm(f) - norm(fnew) < tol * 1.0e-2
                    G, f, λ = new, fnew, max(λ / 5, 1.0e-14)
                    converged && (accepted = false)
                    break
                end
                λ *= 4
            end
            (!accepted || norm(f) < tol) && break
        end
        norm(f) < error && ((best, error) = (G, norm(f)))
        error < 1.0e-10 && break
    end
    return [x .* scale^(1 / 4) for x in best], error
end

# As solve_4_loop_optim without a spatial symmetry. RHS has its four sites in the order of check_loop, the ring NW, NE, SE, SW is its sites 4, 3, 2, 1
function solve_4_loop_second_order(RHS, trivspace, vspace; kwargs...)
    T = scalartype(RHS)
    R = Array{complex(float(T)) === float(T) ? ComplexF64 : Float64}(convert(Array, RHS))
    d, D = size(R, 1), dim(vspace)
    R = reshape(permutedims(R, (4, 8, 3, 7, 2, 6, 1, 5)), d^2, d^2, d^2, d^2)
    G, error = fit_ring(R, D; kwargs...)
    pspace = codomain(RHS)[1]
    # the bonds NW-NE, NE-SE, SE-SW and SW-NW; the legs of a tensor are N, E, S, W
    legs(x, left, right) = (shape = [d, d, 1, 1, 1, 1]; shape[2 + left] = D; shape[2 + right] = D;
                            reshape(left < right ? x : permutedims(x, (1, 3, 2)), shape...))
    spaces(left, right) = pspace ⊗ pspace' ← ⊗((k in (left, right) ? (k <= 2 ? vspace : vspace') : (k <= 2 ? trivspace : trivspace') for k in 1:4)...)
    turns = ((3, 2), (4, 3), (1, 4), (2, 1))
    return [TensorMap(T.(legs(G[k], turns[k]...)), spaces(turns[k]...)) for k in 1:4], error
end
