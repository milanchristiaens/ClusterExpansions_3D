# Truncation of a cube-symmetric 3D PEPO in the environment of the octant CTMRG3D. The bond matrix E of a bond is the network of Tr(O) with this one bond cut open: one leg on the site, the other one on the rest.
# BP (bp_truncation.jl) closes the bond with a product of messages; here the rest of the network has all its correlations. The D largest eigenvectors of E are the directions that the network uses.

struct OctantEnvTruncation <: EnvTruncation
    D::Int
    χenv::Int
    χpeps::Int
    tol::Float64
    maxiter::Int
    flip::Union{Nothing,Matrix}                       # a matrix: average over the two signs of the order parameter
end
OctantEnvTruncation(D::Int; χenv::Int = 6, χpeps::Int = 3, tol = 1.0e-9, maxiter::Int = 600, flip = nothing) = OctantEnvTruncation(D, χenv, χpeps, tol, maxiter, flip)

# The half-network on one side of a bond: the 3x3 layer above the site, with its legs down: 4 corners (NE, NW, SW, SE), 4 edges (n, w, s, e) and the face d.
# The face legs of an edge e[-, +, 1, 2] are U, N (S) for an edge along x, E (W), U for an edge along y and N (S), E (W) for an edge along z (mirror images, see ctmrg3D_octant.jl)
function _octant_layer(env)
    c, e, a = env.c, env.e, env.a
    @tensor h[y, z, p, q, Y, Z] := c[x, y, z] * e[w, x, p, q] * c[w, Y, Z]
    @tensor h2[z, p, q, Z, s, f, g, S, F, G] := (h[y, z, p, q, Y, Z] * e[s, y, g, f]) * e[S, Y, G, F]
    @tensor h3[z, q, Z, s, g, S, G, d, r] := h2[z, p, q, Z, s, f, g, S, F, G] * a[d, f, p, F, r]
    @tensor L[NE, NW, SW, SE, n, w, s, e_, d] := h3[NE, n, NW, s1, e_, s2, w, d, r] * h[s1, SE, r, s, s2, SW]
    return L / norm(L)
end

# This half-network and the layer of the site o, for one block (eG, eH) of two of the four vertical edges (less memory)
function _octant_through_site(L, eG, eH, e, a, o)
    @tensor T[B, C, D, w, s, e_, u, G, y, N, m, z] := L[A, B, C, D, n, w, s, e_, u] * eG[G, A, x, y] * a[N, n, x, m, z]
    @tensor T2[C, D, s, e_, u, G, H, y, N, m, W, l, q] := (T[B, C, D, w, s, e_, u, G, y, N, m, z] * eH[H, B, z, Y]) * a[W, w, Y, l, q]
    @tensor T3[C, D, s, e_, G, H, y, m, l, q, E, d, S] := T2[C, D, s, e_, u, G, H, y, N, m, W, l, q] * o[u, N, E, d, S, W]
    @tensor T4[D, e_, G, H, I, y, m, l, k, t, E, d] := (T3[C, D, s, e_, G, H, y, m, l, q, E, d, S] * e[I, C, r, q]) * a[S, s, r, k, t]
    @tensor K[G, H, I, J, m, l, k, h, d] := (T4[D, e_, G, H, I, y, m, l, k, t, E, d] * e[J, D, t, v]) * a[E, e_, v, h, y]
    return K
end

# The bond matrix E (trace 1) of the traced PEPO o[U, N, E, D, S, W]
function octant_bond_matrix(O::AbstractTensorMap{T,S,0,6}, alg) where {T,S}
    env = CTMRG3DOctant(O; Vv = ComplexSpace(alg.χenv), Vbp = ComplexSpace(alg.χpeps), trunc_env = truncrank(alg.χenv), trunc_bpeps = truncrank(alg.χpeps), miniter = 3, alg.maxiter, alg.tol, init = :bp)
    env, ϵs, _ = leading_boundary(env)
    L, o, D0 = _octant_layer(env), convert(Array, O), dim(space(O, 1))
    E = zeros(eltype(o), D0, D0)
    for g in axes(L, 1), h in axes(L, 2)
        K = _octant_through_site(L, env.e[g:g, :, :, :], env.e[h:h, :, :, :], env.e, env.a, o)
        E += transpose(reshape(K, :, D0)) * reshape(L[g:g, h:h, ntuple(_ -> :, 7)...], :, D0)
    end
    E = (E + transpose(E)) / 2
    return E / tr(E), length(ϵs), ϵs[end]
end

# The bond matrix averaged over the two signs of the order parameter: flip is the rotation of the physical legs that changes the sign, W the same change on a virtual leg.
# With the signs of _leg_signs (every direction is even or odd) this only removes the elements between even and odd directions.
function _average_signs(E, O, flip)
    flip === nothing && return E
    x = convert(Array, O)
    signs = _leg_signs(x, flip, _leg_classes(true))
    signs === nothing || return [signs[1][a] == signs[1][b] ? E[a, b] : zero(E[a, b]) for a in axes(E, 1), b in axes(E, 2)]
    W, res = _leg_symmetry(x / norm(x), flip, _leg_classes(true))
    res > 0.1 && @warn "the flip is not a symmetry of the PEPO (relative difference $res)"
    return (E + W[1] * E * transpose(W[1])) / 2
end

# The D leading eigenvectors of a bond matrix (trace 1), and the weight of the others. Blocks of E without elements between them (even and odd directions) are done one by one.
function _leading_directions(E, D)
    λ, V, todo = Float64[], zeros(size(E, 1), 0), collect(axes(E, 1))
    while !isempty(todo)
        block = [first(todo)]
        while (more = filter(b -> !(b in block) && any(!iszero, E[block, b]), todo); !isempty(more))
            append!(block, more)
        end
        dec, v = eigen(Hermitian(E[block, block])), zeros(size(E, 1), length(block))
        v[block, :] = dec.vectors
        λ, V, todo = vcat(λ, dec.values), hcat(V, v), setdiff(todo, block)
    end
    order = sortperm(abs.(λ); rev = true)
    return V[:, order[1:D]], sum(abs, λ[order[D+1:end]])
end

# O with the projector P on all six legs
function _cut_legs(O, P)
    x = convert(Array, O)
    for k in 3:8
        x = _apply_leg(x, P, k)
    end
    D = size(P, 2)
    legs = [isdual(domain(O)[k]) ? ComplexSpace(D)' : ComplexSpace(D) for k in 1:6]
    return TensorMap(x, codomain(O) ← ⊗(legs...))
end

# O with every leg truncated to D. Returns (O, discarded weight, CTMRG iterations).
function truncate_octant(O::AbstractTensorMap{T,S,2,6}, alg::OctantEnvTruncation) where {T<:Real,S}
    all(k -> dim(domain(O)[k]) <= alg.D, 1:6) && return O, 0.0, 0
    P, disc, its = octant_projector(O, alg)
    return _cut_legs(O, P), disc, its
end
function octant_projector(O::AbstractTensorMap{T,S,2,6}, alg::OctantEnvTruncation) where {T<:Real,S}
    @tensor o[-1 -2 -3 -4 -5 -6] := twist(O, 2)[1 1; -1 -2 -3 -4 -5 -6]
    E, its, ϵ = octant_bond_matrix(flip(permute(o / norm(O), ((), (1, 2, 3, 4, 5, 6))), [4 5 6]), alg)
    ϵ > 1.0e-6 && @warn "OctantEnvTruncation: the environment is not converged after $its iterations (ϵ = $ϵ)"
    P, disc = _leading_directions(_average_signs(E, O, alg.flip), alg.D)
    return P, disc, its
end
