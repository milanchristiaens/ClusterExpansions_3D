# CTMRG3D with octant projectors for an O without any symmetry (CTMRG3DOctantGeneral): one step grows all six sides at once, as CTMRG3DOctant, but with
# 8 different corners, 12 edges and 6 faces, and on every bond two different (oblique) projectors from the two tensors that meet there. O may be real or complex.
# For a cube-symmetric O the two projectors of a bond are equal and it gives the same result as CTMRG3DOctant.

# Axes 1, 2, 3 = x, y, z; for the axis a the next two are b = a + 1 and g = a + 2 (cyclic). Side 1 = positive (EAST, NORTH, UP), side 2 = negative.
#   C[sx, sy, sz][x, y, z]        corner, legs to the x-, y- and z-edge
#   E[a, sb, sg][a-, a+, fg, fb]  edge along a on the sides sb and sg, legs to its two corners and to the g-face and the b-face
#   A[a, s][o, +b, +g, -b, -g]    face, o = the leg to the central O
mutable struct CTMRG3DOctantGeneral{T<:Number, TT} <: CTMRG3D_alg
    O::TT
    o::Array{T,6}
    C::Array{Array{T,3},3}
    E::Array{Array{T,4},3}
    A::Array{Array{T,5},2}
    V::Dict{NTuple{4,Int},Matrix{T}}   # leading vectors of every octant and leg of the last step (start of the next one)
    chi_env::Int
    chi_peps::Int
    miniter::Int
    maxiter::Int
    tol::Float64
    verbosity::Int
    max_seconds::Float64
    face_projector::Symbol             # :lead_weighted or :unweighted, as CTMRG3DOctant
    stagnation_window::Int
    stagnation_factor::Float64
    eigensolver::Symbol                # the leading vectors of ρ_F: :block_lanczos, :block_power or :dense_eigen (see _general_top_eigvecs); :auto -> :block_lanczos
    subspace_tol::Float64              # tolerance of block Lanczos, relative to the largest eigenvalue of ρ_F
end

const _GEN_DENSE = 48                 # an octant leg of at most this dimension: always ρ_F as a dense matrix
const _GEN_OVERSAMPLE = 10
const _GEN_SWEEPS = 4                  # :block_power: products ρ_F·V per step with the start vectors of the last step (6 without them)
_next2(a) = (mod1(a + 1, 3), mod1(a + 2, 3))
_side(o, a, s) = s == 1 ? (3, 2, 1)[a] : (6, 5, 4)[a]    # the leg of O[U, N, E, D, S, W] on side s of axis a

# The start of every method with v = the BP messages (init = :bp): the 3×3×3 cube of O tensors, with each leg that points outward closed by the vector v[k] of that leg k of O.
# A corner has three closed legs, an edge two and a face one; all bonds have the dimension of the legs of O and grow in the CTMRG steps. O needs no symmetry.
function closed_cube(o::Array{T,6}, v) where {T}
    # O with the legs of `closed` contracted with v, the other legs in the order `open`
    function closed_o(open, closed)
        x = reshape(permutedims(o, (open..., closed...)), prod(size(o, k) for k in open), :) * reduce(kron, (v[k] for k in reverse(closed)))
        return reshape(x / norm(x), Tuple(size(o, k) for k in open))
    end
    C = [closed_o(Tuple(_side(o, a, 3 - (sx, sy, sz)[a]) for a in 1:3), Tuple(_side(o, a, (sx, sy, sz)[a]) for a in 1:3)) for sx in 1:2, sy in 1:2, sz in 1:2]
    E = [((b, g) = _next2(a); closed_o((_side(o, a, 2), _side(o, a, 1), _side(o, b, 3 - sb), _side(o, g, 3 - sg)), (_side(o, b, sb), _side(o, g, sg)))) for a in 1:3, sb in 1:2, sg in 1:2]
    A = [((b, g) = _next2(a); closed_o((_side(o, a, 3 - s), _side(o, b, 1), _side(o, g, 1), _side(o, b, 2), _side(o, g, 2)), (_side(o, a, s),))) for a in 1:3, s in 1:2]
    return C, E, A
end

# When D is larger than χenv or χpeps we cut the bonds of the start to their χ largest directions, so that the first step is not more expensive than the others:
# Q = the top χ eigenvectors of the sum of the Gram matrices of the two tensors X and Y that meet there (real, so that Q can go on both ends)
_unfold(x, k) = reshape(permutedims(x, (k, (j for j in 1:ndims(x) if j != k)...)), size(x, k), :)
function _cut_leg(x, k, Q)
    perm = (k, (j for j in 1:ndims(x) if j != k)...)
    return permutedims(reshape(transpose(Q) * _unfold(x, k), size(Q, 2), size(x)[collect(perm[2:end])]...), invperm(perm))
end
_start_projector(X, kx, Y, ky, χ) = eigen(Symmetric(real(_unfold(X, kx) * _unfold(X, kx)' + _unfold(Y, ky) * _unfold(Y, ky)'))).vectors[:, (end - χ + 1):end]

function cut_cube(C, E, A, χenv, χpeps)
    for a in 1:3, sb in 1:2, sg in 1:2
        b, g = _next2(a)
        e = (a, sb, sg)
        # the two corner legs of the edge
        for (leg, s) in ((1, 2), (2, 1))
            c = ntuple(j -> j == a ? s : j == b ? sb : sg, 3)
            size(E[e...], leg) > χenv || continue
            Q = _start_projector(C[c...], a, E[e...], leg, χenv)
            C[c...], E[e...] = _cut_leg(C[c...], a, Q), _cut_leg(E[e...], leg, Q)
        end
        # the legs to the g-face and to the b-face
        for (leg, f, fleg) in ((3, (g, sg), sb == 1 ? 3 : 5), (4, (b, sb), sg == 1 ? 2 : 4))
            size(E[e...], leg) > χpeps || continue
            Q = _start_projector(A[f...], fleg, E[e...], leg, χpeps)
            A[f...], E[e...] = _cut_leg(A[f...], fleg, Q), _cut_leg(E[e...], leg, Q)
        end
    end
    return C, E, A
end

# init: the vectors of closed_cube: the messages of belief propagation (:bp, or :bp_first when BP starts from the first basis vector), ones (:ones) or a random vector per leg (:nishino_okunishi); :random is not a cube of O,
# there all corners, edges and faces are random tensors with the bonds χenv and χpeps. For a real O of a bosonic model use :bp: its hopping bonds
# carry b† and b separately, and a random start can end in an unphysical solution with ⟨b⟩ ≠ ⟨b†⟩
function CTMRG3DOctantGeneral(O::AbstractTensorMap{T,S,0,6}; Vv = oneunit(space(O)[1]), Vbp = oneunit(space(O)[1]), miniter::Int = 5, maxiter::Int = 150, tol::Float64 = 1e-8,
                              verbosity::Int = 0, env0 = nothing, init::Symbol = :bp, init_seed::Int = 1, max_seconds::Real = Inf, face_projector::Symbol = :lead_weighted,
                              stagnation_window::Int = 0, stagnation_factor::Real = 0.5, eigensolver::Symbol = :auto, subspace_tol::Real = max(1e-12, 1e-2 * tol), kwargs...) where {T,S}
    sectortype(O) == Trivial || throw(ArgumentError("CTMRG3DOctantGeneral: O must have no symmetry sectors"))
    eigensolver === :auto && (eigensolver = :block_lanczos)
    eigensolver in (:block_lanczos, :block_power, :dense_eigen) || throw(ArgumentError("eigensolver must be :auto, :block_lanczos, :block_power or :dense_eigen, got :$eigensolver"))
    face_projector in (:lead_weighted, :unweighted) || throw(ArgumentError("face_projector must be :lead_weighted or :unweighted, got :$face_projector"))
    init in (:bp, :bp_first, :ones, :nishino_okunishi, :random) || throw(ArgumentError("init must be :bp, :bp_first, :ones, :nishino_okunishi or :random, got :$init"))
    o = convert(Array, O)
    if env0 === nothing && init === :random
        rng = Random.Xoshiro(init_seed)
        χenv, χpeps = dim(Vv), dim(Vbp)
        random(dims...) = (x = randn(rng, T, dims...); x / norm(x))
        C = [random(χenv, χenv, χenv) for sx in 1:2, sy in 1:2, sz in 1:2]
        E = [random(χenv, χenv, χpeps, χpeps) for a in 1:3, sb in 1:2, sg in 1:2]
        A = [random(size(o, _side(o, a, s)), χpeps, χpeps, χpeps, χpeps) for a in 1:3, s in 1:2]
    elseif env0 === nothing
        rng = Random.Xoshiro(init_seed)
        v = init === :ones ? [ones(T, size(o, k)) for k in 1:6] : init === :nishino_okunishi ? [randn(rng, T, size(o, k)) for k in 1:6] :
            [T.(μ) for μ in bp_fixed_point(O; init = init === :bp_first ? :first : :random, init_seed)[1]]
        C, E, A = cut_cube(closed_cube(o, v)..., dim(Vv), dim(Vbp))
    else
        env0 isa CTMRG3DOctantGeneral || throw(ArgumentError("warm start of CTMRG3DOctantGeneral needs a CTMRG3DOctantGeneral as env0"))
        C, E, A = map(x -> T.(x), env0.C), map(x -> T.(x), env0.E), map(x -> T.(x), env0.A)
    end
    return CTMRG3DOctantGeneral{T,typeof(O)}(O, o, C, E, A, Dict{NTuple{4,Int},Matrix{T}}(), dim(Vv), dim(Vbp), miniter, maxiter, tol, verbosity, Float64(max_seconds), face_projector,
                                             stagnation_window, Float64(stagnation_factor), eigensolver, Float64(subspace_tol))
end

envspace(env::CTMRG3DOctantGeneral) = ℂ^size(env.C[1], 1)

# The singular values of all corners (leg 1 against the rest), the convergence quantity
function corner_spectrum(env::CTMRG3DOctantGeneral)
    s = reduce(vcat, [svdvals(reshape(c, size(c, 1), :)) for c in env.C]) ./ sqrt(8)
    return TensorMap(diagm(s), ℂ^length(s) ← ℂ^length(s))
end

# The tensors of the octant on the sides sides = (sx, sy, sz), seen from the axis a (then b, g), all in the leg order of the positive octant (+, +, +)
function _general_octant(env, sides, a)
    b, g = _next2(a)
    s = (sides[a], sides[b], sides[g])
    edge(ax) = (n = _next2(ax); e = env.E[ax, sides[n[1]], sides[n[2]]]; sides[ax] == 1 ? e : permutedims(e, (2, 1, 3, 4)))
    function face(ax)
        p1, p2 = sides[_next2(ax)[1]] == 1, sides[_next2(ax)[2]] == 1
        return permutedims(env.A[ax, sides[ax]], (1, p1 ? 2 : 4, p2 ? 3 : 5, p1 ? 4 : 2, p2 ? 5 : 3))
    end
    legs = (_side(env.o, g, s[3]), _side(env.o, b, s[2]), _side(env.o, a, s[1]), _side(env.o, g, 3 - s[3]), _side(env.o, b, 3 - s[2]), _side(env.o, a, 3 - s[1]))
    return (; c = permutedims(env.C[sides...], (a, b, g)), ea = edge(a), eb = edge(b), eg = edge(g), fa = face(a), fb = face(b), fg = face(g), o = permutedims(env.o, legs))
end

# The part of the octant that does not touch F_a: c·e_b·e_g·A_a [ca, ob, ug, og, nb, oa, Fba, Fga]
function _general_B(t)
    @tensor t1[cx, cz, oy, ey, uy] := t.c[cx, cy, cz] * t.eb[oy, cy, ey, uy]
    @tensor t2[cx, oy, ey, uy, oz, nz, ez] := t1[cx, cz, oy, ey, uy] * t.eg[oz, cz, nz, ez]
    @tensor B[cx, oy, uy, oz, nz, oE, FyE, FzE] := t2[cx, oy, ey, uy, oz, nz, ez] * t.fa[oE, ez, ey, FyE, FzE]
    return B
end

# The part that touches F_a = (oa, Fag, Fab, Fao): e_a·A_g·A_b·O, times a block V on F_a, and its transpose
function _general_xfwd(V, t)
    dims = (size(t.ea, 1), size(t.fg, 4), size(t.fb, 5), size(t.o, 6))
    V5 = reshape(V, dims..., size(V, 2))
    @tensor X1[cx, ux, nx, FxU, FxN, FxO, β] := t.ea[ox, cx, ux, nx] * V5[ox, FxU, FxN, FxO, β]
    @tensor X2[cx, nx, FxN, FxO, β, oU, uy, FyU] := X1[cx, ux, nx, FxU, FxN, FxO, β] * t.fg[oU, uy, ux, FxU, FyU]
    @tensor X3[cx, FxO, β, oU, uy, FyU, oN, nz, FzN] := X2[cx, nx, FxN, FxO, β, oU, uy, FyU] * t.fb[oN, nx, nz, FzN, FxN]
    @tensor X4[cx, uy, nz, oE, β, FyU, FyO, FzN, FzO] := X3[cx, FxO, β, oU, uy, FyU, oN, nz, FzN] * t.o[oU, oN, oE, FzO, FyO, FxO]
    return X4
end
function _general_xbwd(Y1, t)
    @tensor Y2[β, FyU, FzN, cx, uy, nz, oU, oN, FxO] := Y1[cx, uy, nz, oE, β, FyU, FyO, FzN, FzO] * t.o[oU, oN, oE, FzO, FyO, FxO]
    @tensor Y3[β, FzN, cx, nz, oN, FxO, ux, FxU] := Y2[β, FyU, FzN, cx, uy, nz, oU, oN, FxO] * t.fg[oU, uy, ux, FxU, FyU]
    @tensor Y4[β, cx, FxO, ux, FxU, nx, FxN] := Y3[β, FzN, cx, nz, oN, FxO, ux, FxU] * t.fb[oN, nx, nz, FzN, FxN]
    @tensor R[ox, FxU, FxN, FxO, β] := Y4[β, cx, FxO, ux, FxU, nx, FxN] * t.ea[ox, cx, ux, nx]
    return reshape(R, :, size(R, 5))
end

# ρ_F·V with ρ_F = Q·Q† on the leg F_a of the octant Q, M = B·B† (once per octant and leg)
function _general_rhoV(V, M, t)
    X4 = conj(_general_xfwd(conj(V), t))
    return _general_xbwd(reshape(M * reshape(X4, size(M, 1), :), size(X4)), t)
end

# ρ_F / s as an operator of KrylovKit (s: a scale, so that the tolerance is relative to the largest eigenvalue); for a block we do one product for all its vectors
struct _GeneralRho{T, TT}
    M::Matrix{T}
    t::TT
    s::Float64
end
(op::_GeneralRho)(x::AbstractVector) = vec(_general_rhoV(reshape(x, :, 1), op.M, op.t)) ./ op.s
function KrylovKit.apply(op::_GeneralRho, b::KrylovKit.Block)
    Y = _general_rhoV(reduce(hcat, b.vec), op.M, op.t) ./ op.s
    return KrylovKit.Block([Y[:, j] for j in axes(Y, 2)])
end

# The b = nkeep + _GEN_OVERSAMPLE largest eigenvalues of ρ_F and their vectors, from the start vectors old of the last step (nothing: a random start):
#   :block_lanczos  block Lanczos of KrylovKit until the tolerance; ρ_F is Hermitian, also for a complex O
#   :block_power    a fixed number of products ρ_F·V (_GEN_SWEEPS), without a tolerance
#   :dense_eigen    ρ_F as a dense matrix, then LAPACK; also for a small F, and when Lanczos finds fewer than nkeep vectors
function _general_top_eigvecs(solver, M::Matrix{T}, t, F, nkeep, old; tol) where {T}
    b = min(F, nkeep + _GEN_OVERSAMPLE)
    F <= max(_GEN_DENSE, solver === :block_lanczos ? 4b : 2b) && (solver = :dense_eigen)
    if solver !== :dense_eigen
        V = randn(Random.Xoshiro(1), T, F, b)
        warm = old !== nothing && size(old, 1) == F
        warm && (V[:, 1:min(b, size(old, 2))] = old[:, 1:min(b, size(old, 2))])
        V = Matrix(qr(V).Q)
    end
    if solver === :block_power
        for _ in 1:(warm ? _GEN_SWEEPS : 6)-1
            V = Matrix(qr(_general_rhoV(V, M, t)).Q)
        end
        H = V' * _general_rhoV(V, M, t)
        ev = eigen(Hermitian((H + H') / 2))
        return ev.values, V * ev.vectors
    elseif solver === :block_lanczos
        op = _GeneralRho(M, t, Float64(norm(_general_rhoV(V[:, 1:1], M, t))))      # estimate of the largest eigenvalue
        alg = BlockLanczos(; krylovdim = 3b, maxiter = 10, tol, verbosity = 0)
        # it stops with an ArgumentError when ρ_F has too few nonzero eigenvalues, as in CTMRG3DOctant
        sol = try
            @timeit to "general octant: block Lanczos" eigsolve(op, KrylovKit.Block([V[:, j] for j in 1:b]), b, :LR, alg)
        catch err
            err isa ArgumentError || rethrow()
            nothing
        end
        if sol !== nothing && sol[3].converged >= nkeep
            k = min(b, length(sol[1]))
            return op.s .* sol[1][1:k], reduce(hcat, sol[2][1:k])
        end
    end
    ρ = @timeit to "general octant: dense ρ_F" _general_rhoV(Matrix{T}(I, F, F), M, t)
    ev = eigen(Hermitian((ρ + ρ') / 2))
    return ev.values, ev.vectors
end

# L with Q·Q† ≈ L·L† (the leading vectors of ρ_F times the square root of the eigenvalues)
function _general_sqrt_rho(env, sides, a, nkeep)
    t = _general_octant(env, sides, a)
    B = _general_B(t)
    dims = size(B)
    Bm = reshape(permutedims(B, (1, 3, 5, 6, 2, 4, 7, 8)), dims[1] * dims[3] * dims[5] * dims[6], :)
    M = Bm * Bm'
    F = size(t.ea, 1) * size(t.fg, 4) * size(t.fb, 5) * size(t.o, 6)
    b = min(F, nkeep + _GEN_OVERSAMPLE)
    key = (sides..., a)
    λ, V = _general_top_eigvecs(env.eigensolver, M, t, F, nkeep, get(env.V, key, nothing); tol = env.subspace_tol)
    order = [i for i in sortperm(λ; rev = true) if λ[i] > 1e-14 * maximum(λ)]
    V = V[:, order[1:min(b, end)]]
    env.V[key] = V
    return V * Diagonal(sqrt.(λ[order[1:min(b, end)]] ./ maximum(λ)))
end

# The two projectors of a bond between L₊ (positive side) and L₋ (negative side), keeping the largest singular values of L₊ᵀ·L₋: the bond becomes P₊·P₋ᵀ
function _oblique_pair(Lp, Lm, nkeep)
    dec = svd(transpose(Lp) * Lm)
    k = min(nkeep, count(>(1e-13 * dec.S[1]), dec.S))
    s = Diagonal(1 ./ sqrt.(dec.S[1:k]))
    return Lm * dec.V[:, 1:k] * s, Lp * conj(dec.U[:, 1:k]) * s
end

# The enlarged edge along a on the sides sb, sg, its two corner bonds projected with Pm (a- leg) and Pp (a+ leg): [i, j, (leg to the g-face), (leg to the b-face)]
function _general_edge(env, a, sb, sg, Pm, Pp)
    b, g = _next2(a)
    sides = ntuple(k -> k == b ? sb : k == g ? sg : 1, 3)
    t = _general_octant(env, sides, a)
    dims = (size(t.ea, 1), size(t.fg, 4), size(t.fb, 5), size(t.o, 6))
    dimsp = (size(t.ea, 2), size(t.fg, 2), size(t.fb, 3), size(t.o, 3))
    Q, P = reshape(Pm, dims..., :), reshape(Pp, dimsp..., :)
    @tensor T1[xp, u, xm, ym, oN, Oe, Od, Ow, Os] := t.fg[oU, xp, u, xm, ym] * t.o[oU, oN, Oe, Od, Os, Ow]
    @tensor EP[op, u, n, xm, xm2, Ow, i] := t.ea[om, op, u, n] * Q[om, xm, xm2, Ow, i]
    @tensor T2[xp, ym, Os, Oe, Od, oN, op, n, xm2, i] := T1[xp, u, xm, ym, oN, Oe, Od, Ow, Os] * EP[op, u, n, xm, xm2, Ow, i]
    @tensor T3[xp, ym, Os, Oe, xp2, zm, Od, op, i] := T2[xp, ym, Os, Oe, Od, oN, op, n, xm2, i] * t.fb[oN, n, xp2, zm, xm2]
    @tensor Et[i, j, ym, Os, zm, Od] := T3[xp, ym, Os, Oe, xp2, zm, Od, op, i] * P[op, xp, xp2, Oe, j]
    return reshape(Et, size(Et, 1), size(Et, 2), size(Et, 3) * size(Et, 4), size(Et, 5) * size(Et, 6))
end

function ctmrgstep(env::CTMRG3DOctantGeneral)
    χn, pn = env.chi_env, env.chi_peps
    # the corner bonds: P[a, sb, sg][s] is the projector of the tensor on side s of the bond along a on the sides sb, sg
    P = @timeit to "general octant: P_c" [begin
        b, g = _next2(a)
        L = [_general_sqrt_rho(env, ntuple(k -> k == a ? s : k == b ? sb : sg, 3), a, χn) for s in 1:2]
        _oblique_pair(L[1], L[2], χn)
    end for a in 1:3, sb in 1:2, sg in 1:2]
    pc(sides, a) = (n = _next2(a); P[a, sides[n[1]], sides[n[2]]][sides[a]])
    Cn = @timeit to "general octant: new C" [begin
        sides = (sx, sy, sz)
        t = _general_octant(env, sides, 1)
        X4 = _general_xfwd(pc(sides, 1), t)
        B = _general_B(t)
        P2 = reshape(pc(sides, 2), size(t.eb, 1), size(t.fa, 4), size(t.fg, 5), size(t.o, 5), :)
        P3 = reshape(pc(sides, 3), size(t.eg, 1), size(t.fb, 4), size(t.fa, 5), size(t.o, 4), :)
        @tensor opt = true c[i, j, k] := X4[cx, uy, nz, oE, i, FyU, FyO, FzN, FzO] * B[cx, oy, uy, oz, nz, oE, FyE, FzE] * P2[oy, FyE, FyU, FyO, j] * P3[oz, FzN, FzE, FzO, k]
        c / norm(c)
    end for sx in 1:2, sy in 1:2, sz in 1:2]
    Et = @timeit to "general octant: enlarged E" [_general_edge(env, a, sb, sg, P[a, sb, sg][1], P[a, sb, sg][2]) for a in 1:3, sb in 1:2, sg in 1:2]
    # the face bonds: the enlarged edge as a matrix (leg to that face) × (rest); :lead_weighted closes its corner legs with the leading vectors of the new corners
    lead(sides, a) = (c = Cn[sides...]; m = reshape(permutedims(c, (a, _next2(a)...)), size(c, a), :); u = svd(m).U[:, 1])
    function face_matrix(a, sb, sg, leg)
        b, g = _next2(a)
        x = Et[a, sb, sg]
        if env.face_projector === :lead_weighted
            vm, vp = lead(ntuple(k -> k == a ? 2 : k == b ? sb : sg, 3), a), lead(ntuple(k -> k == a ? 1 : k == b ? sb : sg, 3), a)
            @tensor m[k, l] := vm[i] * vp[j] * x[i, j, k, l]
            return leg == 3 ? m : permutedims(m)
        end
        return leg == 3 ? reshape(permutedims(x, (3, 1, 2, 4)), size(x, 3), :) : reshape(permutedims(x, (4, 1, 2, 3)), size(x, 4), :)
    end
    # Pf[f, s, d][side]: the face f on side s, its bond along d (1: the next axis, 2: the one after)
    Pf = @timeit to "general octant: P_f" [begin
        b, g = _next2(f)
        # the bond along b is seen by the edges along g (their next axes are f, b), the bond along g by the edges along b (next axes g, f)
        d == 1 ? _oblique_pair(face_matrix(g, s, 1, 4), face_matrix(g, s, 2, 4), pn) : _oblique_pair(face_matrix(b, 1, s, 3), face_matrix(b, 2, s, 3), pn)
    end for f in 1:3, s in 1:2, d in 1:2]
    En = [begin
        b, g = _next2(a)
        # leg 3 goes to the g-face along b (for g the axis b is the second next), leg 4 to the b-face along g (for b the first next)
        P3, P4, x = Pf[g, sg, 2][sb], Pf[b, sb, 1][sg], Et[a, sb, sg]
        @tensor e[i, j, k, l] := x[i, j, k2, l2] * P3[k2, k] * P4[l2, l]
        e / norm(e)
    end for a in 1:3, sb in 1:2, sg in 1:2]
    An = @timeit to "general octant: new A" [begin
        b, g = _next2(a)
        f = env.A[a, s]
        os = permutedims(env.o, (_side(env.o, a, s), _side(env.o, b, 1), _side(env.o, g, 1), _side(env.o, a, 3 - s), _side(env.o, b, 2), _side(env.o, g, 2)))
        # the + leg of a face lies on the negative side of its bond
        Q = [reshape(Pf[a, s, d][side], size(f, 1 + d + (side == 2 ? 0 : 2)), :, size(Pf[a, s, d][side], 2)) for d in 1:2, side in 1:2]
        Qbp, Qgp, Qbm, Qgm = Q[1, 2], Q[2, 2], Q[1, 1], Q[2, 1]
        @tensor AO[p1, p2, p3, p4, bp, gp, d, bm, gm] := f[oA, p1, p2, p3, p4] * os[oA, bp, gp, d, bm, gm]
        @tensor x[d, k1, k2, k3, k4] := AO[p1, p2, p3, p4, bp, gp, d, bm, gm] * Qbp[p1, bp, k1] * Qgp[p2, gp, k2] * Qbm[p3, bm, k3] * Qgm[p4, gm, k4]
        x / norm(x)
    end for a in 1:3, s in 1:2]
    env.C, env.E, env.A = Cn, En, An
    return corner_spectrum(env)
end

# The faces, edges and corners of a CTMRG3D from the arrays C, E, A of CTMRG3DOctantGeneral (positions and leg order: the header of ctmrg3D_helpers.jl); the bonds are padded with
# zeros to equal dimensions
function ctmrg3d_tensors(O::AbstractTensorMap, Cg, Eg, Ag; Vp = space(O)[1]')
    T = scalartype(O)
    χ = maximum(maximum(size(c)) for c in Cg)
    p = maximum(maximum(size(f)[2:5]) for f in Ag)
    pad(x, dims) = (y = zeros(T, dims); y[map(n -> 1:n, size(x))...] = x; y)
    A0, E0, C0 = CTMRG3D_init(O; Vp, Vbp = ℂ^p, Vv = ℂ^χ)       # only for the spaces
    c(s, perm) = permutedims(pad(Cg[s...], (χ, χ, χ)), perm)
    e(k, perm) = permutedims(pad(Eg[k...], (χ, χ, p, p)), perm)
    f(k, perm) = (x = Ag[k...]; permutedims(pad(x, (size(x, 1), p, p, p, p)), perm))
    odd, even = (3, 2, 1), (2, 3, 1)
    Cs = [c((2, 1, 1), odd), c((1, 1, 1), even), c((1, 2, 1), odd), c((2, 2, 1), even), c((2, 1, 2), even), c((1, 1, 2), odd), c((1, 2, 2), even), c((2, 2, 2), odd)]
    # E[a, sb, sg]: x-edges (y, z), y-edges (z, x), z-edges (x, y)
    Es = [e((1, 1, 1), (1, 3, 2, 4)), e((2, 1, 1), (1, 3, 2, 4)), e((1, 2, 1), (1, 4, 2, 3)), e((2, 1, 2), (2, 3, 1, 4)),
          e((3, 2, 1), (1, 4, 2, 3)), e((3, 1, 1), (2, 4, 1, 3)), e((3, 1, 2), (1, 4, 2, 3)), e((3, 2, 2), (2, 4, 1, 3)),
          e((1, 1, 2), (1, 4, 2, 3)), e((2, 2, 1), (2, 3, 1, 4)), e((1, 2, 2), (1, 3, 2, 4)), e((2, 2, 2), (1, 3, 2, 4))]
    As = [f((3, 1), (1, 3, 4, 5, 2)), f((2, 1), (1, 4, 5, 2, 3)), f((1, 1), (1, 3, 4, 5, 2)), f((2, 2), (1, 2, 5, 4, 3)), f((1, 2), (1, 3, 2, 5, 4)), f((3, 2), (1, 5, 4, 3, 2))]
    return [TensorMap(x, space(A0[k])) for (k, x) in enumerate(As)], [TensorMap(x, space(E0[k])) for (k, x) in enumerate(Es)], [TensorMap(x, space(C0[k])) for (k, x) in enumerate(Cs)]
end

# The 27 tensors of a CTMRG3D with the same environment
function expand_to_ctmrg3d(env::CTMRG3DOctantGeneral)
    A, E, C = ctmrg3d_tensors(env.O, env.C, env.E, env.A)
    env27 = CTMRG3D(env.O; Vv = ℂ^dim(space(C[1], 1)), Vbp = ℂ^dim(space(A[1], 2)), init = :ones)
    env27.A[:], env27.E[:], env27.C[:] = A, E, C
    return env27
end

contract_onesite(env::CTMRG3DOctantGeneral, M; kwargs...) = contract_onesite(expand_to_ctmrg3d(env), M; kwargs...)
contract_onesite_dispatch(env::CTMRG3DOctantGeneral, M, ram_gib::Nothing; kwargs...) = contract_onesite(expand_to_ctmrg3d(env), M)
contract_onesite_dispatch(env::CTMRG3DOctantGeneral, M, ram_gib::Real; kwargs...) = contract_onesite_auto(expand_to_ctmrg3d(env), M; ram_gib, kwargs...)
