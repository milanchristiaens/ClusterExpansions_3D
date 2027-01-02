# Imaginary time evolution of a 3D PEPO in which every cut uses the environment of the final β, for all models. The observables at β are those of Tr(ρ(β - t)·ρ(t)), so the cut of ρ(t) must keep the directions
# that are important in this network, and not those of Tr(ρ(t)). We take ρ(β - t) from a first evolution with the cut of BP at every step, which is the same for all β, and use BP for the two layers.
# After every cut a factor on the excited directions gives back what the cut takes from the observables.

# We write every leg in directions that are real or imaginary and even or odd under the flip, and average the bond matrix over the rotations of the order parameter. The product of ρ(t) with the layer of
# one time step is never made: we only contract with it, so a larger D fits in memory.

# How one kind of leg changes under the symmetries, in the directions that we use:
#   metric: 1 for a real direction and -1 for an imaginary one (its φ = i appears at both ends of a bond)
#   flip:   the sign under the flip of the order parameter;  keep: the sign under a symmetry that keeps the order parameter
#   odd:    -1 for the directions with an odd number of operators
#   turn:   the rotation of the order parameter over 45 degrees;  turn2: a second one, complex, with its conjugate on the other sublattice (nothing without these symmetries)
struct LegSymmetry
    metric::Vector{Float64}
    flip::Vector{Float64}
    keep::Vector{Float64}
    odd::Vector{Float64}
    turn::Union{Nothing,Matrix{Float64}}
    turn2::Union{Nothing,Matrix{ComplexF64}}
end
_no_symmetry() = LegSymmetry([1.0], [1.0], [1.0], [1.0], ones(1, 1), ones(ComplexF64, 1, 1))
Base.length(s::LegSymmetry) = length(s.metric)

# A real PEPO x[p, p', U, N, E, D, S, W] with the symmetry of every class of legs (classes as _leg_classes, numbered 1, 2)
struct RealPEPO
    x::Array{Float64,8}
    legs::Vector{LegSymmetry}
    classes::NTuple{6,Int}
end

# ρ(t) = A times the layer of one time step: elements[l] is the operator of the layer with directions l on its six legs, for at most LAYER_EXCITED legs away from the first direction
struct LayerProduct
    A::RealPEPO
    elements::Dict{NTuple{6,Int},Matrix{Float64}}
    n::NTuple{6,Int}
    legs::Vector{LegSymmetry}
    classes::NTuple{6,Int}
    orders::Dict{Vector{Int},Array{Float64}}             # copies of A.x with another order of the legs
end
const LAYER_EXCITED = 3                                   # in the cuts
const LAYER_EXCITED_BP = 2                                # in the BP messages
const AnyPEPO = Union{RealPEPO,LayerProduct}
_physical(A::RealPEPO) = size(A.x, 1)
_physical(X::LayerProduct) = size(X.A.x, 1)
_nclasses(A) = length(A.legs)
_first_leg(A, c) = findfirst(==(c), A.classes)

# D: directions kept in the second evolution (fewer when the cut would split directions that belong together); D_first: those of the first evolution, which only gives the environment; flip, keep, turn, turn2: the one-site operators of the symmetries of LegSymmetry;
# spin: the odd directions are all but the first one, otherwise those of the flip; weight: of the uniform response (BPEnvTruncation) in the first evolution and the last cut;
# loops: the lengths of the loops around the bond in the cuts of the evolution; last_loops: those in the observables that the last cut keeps
struct FinalEnvTruncation <: EnvTruncation
    D::Int
    D_first::Int
    flip::Matrix
    keep::Union{Nothing,Matrix}
    turn::Union{Nothing,Matrix}
    turn2::Union{Nothing,Matrix}
    spin::Bool
    weight::Float64
    loops::Vector{Int}
    last_loops::Vector{Int}
    tol::Float64
end
FinalEnvTruncation(D::Int; D_first = D, flip, keep = nothing, turn = nothing, turn2 = nothing, spin = false, weight = 1.0e-4, loops = [4], last_loops = [4, 6, 8], tol = 1.0e-7) =
    FinalEnvTruncation(D, D_first, flip, keep, turn, turn2, spin, weight, loops, last_loops, tol)
const SMALLEST_ORDER = 1.0e-4                             # below this there is no order, and then we do not keep the order parameter in the cuts

# ----------------------------------------------------------------------------------------------------------------------
# The symmetries of the legs
# ----------------------------------------------------------------------------------------------------------------------
# φ of two imaginary directions together is i·i = -1, not 1
function _stack_legs(a::LegSymmetry, b::LegSymmetry)
    q = Diagonal([ma < 0 && mb < 0 ? -1.0 : 1.0 for ma in a.metric for mb in b.metric])
    return LegSymmetry(kron(a.metric, b.metric), kron(a.flip, b.flip), kron(a.keep, b.keep), kron(a.odd, b.odd), a.turn === nothing || b.turn === nothing ? nothing : q * kron(a.turn, b.turn) * q,
                       a.turn2 === nothing || b.turn2 === nothing ? nothing : kron(a.turn2, b.turn2))
end
function _cut_leg(s::LegSymmetry, P)
    signs(v) = [sign(sum(v .* abs2.(P[:, j]))) for j in axes(P, 2)]
    turned(W) = W === nothing ? nothing : pinv(P) * W * P
    return LegSymmetry(signs(s.metric), signs(s.flip), signs(s.keep), signs(s.odd), turned(s.turn), turned(s.turn2))
end
_phases(s::LegSymmetry) = [m > 0 ? complex(1.0) : 1.0im for m in s.metric]
_blocks(s::LegSymmetry) = filter(!isempty, [findall((s.metric .== a) .& (s.flip .== b) .& (s.keep .== c)) for a in (1, -1) for b in (1, -1) for c in (1, -1)])

# The PEPO of one time step in these directions. The slices with only one leg away from its first direction give the action of every symmetry on that leg.
function _real_pepo(O, alg::FinalEnvTruncation, rot)
    x = ComplexF64.(convert(Array, O))
    d = size(x, 1)
    classes = map(c -> findfirst(==(c), unique(_leg_classes(rot))), _leg_classes(rot))
    one_leg(z, k) = transpose(reshape(z[ntuple(i -> i <= 2 || i == k ? Colon() : 1, 8)...], d^2, :))
    act(U) = reshape(kron(conj(U), U) * reshape(x, d^2, :), size(x))
    legs, V = LegSymmetry[], Matrix{ComplexF64}[]
    for c in 1:maximum(classes)
        k = findfirst(==(c), classes) + 2
        inverse = pinv(one_leg(x, k); rtol = 1.0e-9)
        on_leg(U) = one_leg(act(U), k) * inverse
        symmetric(M) = Symmetric(real(M + M') / 2)
        n = size(x, k)
        real_part = symmetric(conj(one_leg(x, k)) * inverse)
        flip = symmetric(on_leg(alg.flip))
        keep = alg.keep === nothing ? Symmetric(Matrix(1.0I, n, n)) : symmetric(on_leg(alg.keep))
        order = (k, setdiff(1:8, k)...)
        y = reshape(permutedims(x, order), n, :)
        gram = symmetric(y * y')
        # the common eigenvectors, the largest weight first
        B = eigen(Symmetric(Matrix(4real_part + 2flip + keep) + 1.0e-3 * gram / tr(gram))).vectors
        B = B[:, sortperm([dot(b, gram, b) for b in eachcol(B)]; rev = true)]
        signs(M) = [sign(dot(b, M, b)) for b in eachcol(B)]
        turned(U) = B' * on_leg(U) * B
        metric = signs(real_part)
        turn = alg.turn === nothing ? nothing : (s = svd(real(turned(alg.turn))); s.U * s.Vt)
        push!(legs, LegSymmetry(metric, signs(flip), signs(keep), alg.spin ? [1.0; -ones(n - 1)] : signs(flip), turn, alg.turn2 === nothing ? nothing : turned(alg.turn2)))
        push!(V, B * Diagonal([m > 0 ? complex(1.0) : -1.0im for m in metric]))
    end
    z = foldl((z, k) -> _apply_leg(z, V[classes[k-2]], k), 3:8; init = x)
    norm(imag(z)) < 1.0e-6 * norm(z) || @warn "FinalEnvTruncation: the PEPO of one time step has no real form, imaginary part $(norm(imag(z)) / norm(z))"
    return RealPEPO(real(z), legs, classes)
end

# The PEPO as a tensor of the package: complex when there are imaginary directions
function _to_tensormap(A::RealPEPO, O)
    x = all(all(s.metric .> 0) for s in A.legs) ? A.x : foldl((x, k) -> _apply_leg(x, Matrix(Diagonal(_phases(A.legs[A.classes[k-2]]))), k), 3:8; init = ComplexF64.(A.x))
    return TensorMap(x, codomain(O) ← ⊗([isdual(domain(O)[k]) ? ComplexSpace(size(x, k + 2))' : ComplexSpace(size(x, k + 2)) for k in 1:6]...))
end

# ----------------------------------------------------------------------------------------------------------------------
# Contractions
# ----------------------------------------------------------------------------------------------------------------------
function _layer_product(A::RealPEPO, L::RealPEPO)
    d, n = size(L.x, 1), size(L.x)[3:8]
    elements = Dict{NTuple{6,Int},Matrix{Float64}}()
    for l in CartesianIndices(n)
        a = L.x[:, :, l]
        count(>(1), Tuple(l)) <= LAYER_EXCITED && !iszero(a) && (elements[Tuple(l)] = kron(Matrix(1.0I, d, d), a))
    end
    return LayerProduct(A, elements, n, _stack_legs.(A.legs, L.legs), A.classes, Dict{Vector{Int},Array{Float64}}())
end
_stack(A::RealPEPO, L::RealPEPO) = RealPEPO(_stack_pepos(A.x, L.x), _stack_legs.(A.legs, L.legs), A.classes)

# x with the matrix H[k] on leg k (the legs with H[k] = nothing stay open)
_apply_legs(A::RealPEPO, H; excited = 0) = foldl((y, k) -> H[k-2] === nothing ? y : _apply_leg(y, H[k-2], k), 8:-1:3; init = A.x)
function _apply_legs(X::LayerProduct, H; excited = LAYER_EXCITED_BP)
    d, D = _physical(X), size(X.A.x)[3:8]
    m = [H[k] === nothing ? D[k] : size(H[k], 2) for k in 1:6]
    open, closed = findall(isnothing, H), findall(!isnothing, H)
    y = reshape(_layer_columns(X, H, open, closed; excited), d, d, m[open]..., m[closed]..., (X.n[k] for k in open)...)
    no = length(open)
    order = Any[H[k] === nothing ? (8 + findfirst(==(k), open), 2 + findfirst(==(k), open)) : (2 + no + findfirst(==(k), closed),) for k in 1:6]
    return reshape(permutedims(y, (1, 2, reduce((a, b) -> (a..., b...), order)...)), d, d, (H[k] === nothing ? X.n[k] * D[k] : m[k] for k in 1:6)...)
end
# The same with the order (physical, open legs of A, closed legs) and one column for every choice of the open legs of the layer
function _layer_columns(X::LayerProduct, H, open, closed; excited)
    x = X.A.x
    d, D = size(x, 1), size(x)[3:8]
    # closed legs, physical legs, open legs: every contraction is one matrix product that brings the leg to the end
    reordered() = permutedims(x, (closed .+ 2..., 1, 2, open .+ 2...))
    y0 = length(open) > 1 ? reordered() : get!(reordered, X.orders, closed)
    slices = [H[k] === nothing ? Matrix{Float64}[] : [reshape(H[k], X.n[k], D[k], :)[l, :, :] for l in 1:X.n[k]] for k in 1:6]
    m = [H[k] === nothing ? D[k] : size(H[k], 2) for k in 1:6]
    n_open = Int[X.n[k] for k in open]
    out = zeros(d^2 * prod(m), prod(n_open; init = 1))
    paths, ends = Set{Vector{Int}}(), Dict{Vector{Int},Vector{Tuple{Int,Matrix{Float64}}}}()
    for (l, a) in X.elements
        count(>(1), l) <= excited || continue
        path = [l[k] for k in closed]
        foreach(i -> push!(paths, path[1:i]), eachindex(path))
        column = isempty(open) ? 1 : LinearIndices(Tuple(n_open))[(l[k] for k in open)...]
        push!(get!(ends, path, Tuple{Int,Matrix{Float64}}[]), (column, a))
    end
    buffers = [zeros(0) for _ in closed]
    function walk(y, i, path)
        if i > length(closed)
            foreach(((column, a),) -> mul!(reshape(view(out, :, column), d^2, :), a, reshape(y, d^2, :), 1.0, 1.0), ends[path])
            return
        end
        k = closed[i]
        Y = reshape(y, D[k], :)
        length(buffers[i]) == size(Y, 2) * m[k] || (buffers[i] = zeros(size(Y, 2) * m[k]))
        for l in 1:X.n[k]
            [path; l] in paths || continue
            mul!(reshape(buffers[i], :, m[k]), transpose(Y), slices[k][l])
            walk(buffers[i], i + 1, [path; l])
        end
    end
    walk(y0, 1, Int[])
    return out
end

function _cut(A::AnyPEPO, P)
    x = _apply_legs(A, [P[c] for c in A.classes]; excited = LAYER_EXCITED)
    return RealPEPO(x, _cut_leg.(A.legs, P), A.classes)
end
_normalized(A::RealPEPO) = (n = norm(A.x); (RealPEPO(A.x / n, A.legs, A.classes), log(n)))

# the physical legs traced, with the vectors v on the legs that are not in open
function _close_trace(A::AnyPEPO, v, open)
    y = _apply_legs(A, [k in open ? nothing : reshape(v[A.classes[k]] .* A.legs[A.classes[k]].metric, :, 1) for k in 1:6]; excited = LAYER_EXCITED)
    return dropdims(sum(selectdim(selectdim(y, 1, i), 1, i) for i in axes(y, 1)); dims = Tuple(setdiff(1:6, open)))
end
function _close_physical(A::AnyPEPO, v, open)
    y = _apply_legs(A, [k in open ? nothing : reshape(v[A.classes[k]] .* A.legs[A.classes[k]].metric, :, 1) for k in 1:6]; excited = LAYER_EXCITED)
    return reshape(y, size(y, 1)^2, :)
end

# ----------------------------------------------------------------------------------------------------------------------
# BP of the trace
# ----------------------------------------------------------------------------------------------------------------------
# The directions that a message can have when the order parameter keeps its direction: even under keep, and in the part that turns no imaginary directions
function _message_part(s::LegSymmetry)
    Q = Diagonal(Float64.(s.keep .> 0))
    (s.turn === nothing || all(s.metric .> 0)) && return Matrix(Q)
    φ = Diagonal(_phases(s))
    fixed = real(φ' * sum(s.turn^j for j in 0:7) / 8 * φ)
    return fixed + (I - fixed) * Diagonal(Float64.(s.metric .> 0)) * (I - fixed)
end

# the linear response of the messages: T, the part of every class in it, and the norms λ
function _message_response(A, v)
    ends = cumsum([0; length.(v)])
    parts = [ends[c]+1:ends[c+1] for c in eachindex(v)]
    T, λ = zeros(ends[end], ends[end]), zeros(length(v))
    for c in eachindex(v)
        k = _first_leg(A, c)
        λ[c] = dot(_close_trace(A, v, (k,)), v[c])
        for j in setdiff(1:6, k)
            t = _close_trace(A, v, (min(j, k), max(j, k)))
            t = j < k ? permutedims(t) : t
            T[parts[c], parts[A.classes[j]]] += (I - v[c] * v[c]') * t * Diagonal(A.legs[A.classes[j]].metric) / λ[c]
        end
    end
    return T, parts, λ
end

# A stable fixed point of BP: iterations, then Newton steps; next to an unstable one we start again. start: the messages of the previous step.
# With a field on the order parameter the opposite order is a second stable solution: after a new start we take the one with the largest free energy
function _trace_messages(A::AnyPEPO; start = nothing, tol = 1.0e-11)
    Q = _message_part.(A.legs)
    v = [normalize(Q[c] * (start === nothing ? randn(Random.Xoshiro(1), length(A.legs[c])) : start[c])) for c in eachindex(Q)]
    v, ok, direct = _stable_messages(A, v, Q; iterations = start === nothing ? 300 : 60, tol)
    ok || start === nothing || return _trace_messages(A; tol)
    if !ok
        # from both signs of the order parameter
        found = [_many_iterations(A, u, Q; tol) for u in (v, _flipped(A, v))]
        v, ok = found[last(findmax(((u, stable),) -> (stable, _free_energy(A, u)), found))]
    end
    ok || @warn "FinalEnvTruncation: no stable BP solution of the trace"
    (start !== nothing && direct) || !ok && return v
    w, ok, _ = _stable_messages(A, _flipped(A, v), Q; iterations = 60, tol)
    return ok && _free_energy(A, w) > _free_energy(A, v) + 1.0e-12 ? w : v
end
_flipped(A, v) = [(u = A.legs[c].flip .* v[c]; dot(u, v[c]) < 0 ? -u : u) for c in eachindex(v)]
# the messages, if they are stable, and if we found them without a new start
function _stable_messages(A, v, Q; iterations, tol)
    QQ = cat(Q...; dims = (1, 2))
    new(v) = [(u = normalize(Q[c] * _close_trace(A, v, (_first_leg(A, c),))); dot(u, v[c]) < 0 ? -u : u) for c in eachindex(v)]
    distance(v) = (w = new(v); (w, norm(reduce(vcat, w) - reduce(vcat, v))))
    for round in 1:15
        ϵ = Inf
        for _ in 1:(round == 1 ? iterations : 60)
            v, ϵ = distance(v)
            ϵ < tol && break
        end
        w, ϵ = distance(v)
        for _ in 1:40
            ϵ < tol && break
            T, parts, _ = _message_response(A, v)
            step = (I - QQ * T * QQ) \ (reduce(vcat, w) - reduce(vcat, v))
            step *= min(1, 0.2 / norm(step))
            better = false
            for h in (1, 0.5, 0.2, 0.05)
                z = reduce(vcat, v) + h * step
                v_h = [normalize(z[p]) for p in parts]
                w_h, ϵ_h = distance(v_h)
                ϵ_h < ϵ && ((v, w, ϵ, better) = (v_h, w_h, ϵ_h, true); break)
            end
            better || break
        end
        ϵ < 1.0e-9 || continue
        T, parts, _ = _message_response(A, v)
        modes = eigen(QQ * T * QQ)
        k = argmax(abs.(modes.values))
        abs(modes.values[k]) < 1 && return v, true, round == 1
        z = reduce(vcat, v) + (round % 4 < 2 ? 0.1 : -0.1) * normalize(real(modes.vectors[:, k]))
        u = _flipped(A, v)
        v = isodd(round) && norm(reduce(vcat, u) - reduce(vcat, v)) > 1.0e-2 ? u : [normalize(z[p]) for p in parts]
    end
    return v, false, false
end
# Next to the transition the search above can always come back to a solution that is not stable. From a point next to it, BP iterations without anything else end in a stable one
function _many_iterations(A, v, Q; tol, maxiter = 20000)
    rng = Random.Xoshiro(1)
    v = [normalize(v[c] + 0.01 * Q[c] * randn(rng, length(v[c]))) for c in eachindex(v)]
    for _ in 1:maxiter
        w = [(u = normalize(Q[c] * _close_trace(A, v, (_first_leg(A, c),))); dot(u, v[c]) < 0 ? -u : u) for c in eachindex(v)]
        change = norm(reduce(vcat, w) - reduce(vcat, v))
        v = w
        change < tol && break
    end
    QQ = cat(Q...; dims = (1, 2))
    T, = _message_response(A, v)
    return v, maximum(abs, eigen(QQ * T * QQ).values) < 1
end
# ln Z per site of BP
function _free_energy(A, v)
    ρ = reshape(_close_physical(A, v, ()), _physical(A), :)
    return log(abs(tr(ρ))) - sum(log(abs(sum(abs2.(v[c]) .* A.legs[c].metric))) for c in A.classes[1:3])
end

# ⟨op⟩ of BP for every operator, and the free energy
function _trace_observables(A::AnyPEPO, ops)
    v = _trace_messages(A)
    ρ = reshape(_close_physical(A, v, ()), _physical(A), :)
    return [dot(vec(transpose(op)), vec(ρ)) / tr(ρ) for op in ops], _free_energy(A, v)
end

# The mean of a bond matrix over the rotations. gram: G = S·S† of the response S, otherwise G = M·Mᵀ of the messages
function _mean_over_turns(G, s::LegSymmetry; gram)
    s.turn === nothing && s.turn2 === nothing && return G
    φ = Diagonal(_phases(s))
    φ2 = gram ? φ' : φ
    first_turn(G) = s.turn === nothing ? G : (Z = φ * G * φ2; Z = real(φ' * sum(s.turn^j * Z * (s.turn^j)' for j in 0:7) / 8 * φ2'); (Z + Z') / 2)
    second_turn(G) = s.turn2 === nothing ? G : real(sum(s.turn2^j * G * (s.turn2^j)' for j in 0:7)) / 8
    # two rotations that do not commute: we repeat both until nothing changes
    for _ in 1:(s.turn === nothing || s.turn2 === nothing ? 1 : 12)
        G = first_turn(second_turn(G))
    end
    return G
end

# The bond matrices of the response to the same operator on every site (as _bp_uniform_grams)
function _uniform_grams(A::AnyPEPO, weight; start = nothing)
    v = _trace_messages(A; start)
    T, parts, λ = _message_response(A, v)
    T *= 0.9999
    # the soft directions, in which the order parameter turns, may not diverge
    Q = cat(_message_part.(A.legs)...; dims = (1, 2))
    turning = (I - Q) * T * (I - Q)
    largest = maximum(abs, eigen(turning).values; init = 0.0)
    largest > 0.99 && (T = Q * T * Q + turning * 0.99 / largest)
    # next to the transition of BP there may be no stable messages, and then the sum below would diverge
    largest = maximum(abs, eigen(T).values)
    largest > 0.9999 && (T *= 0.9999 / largest)
    S = reduce(vcat, [(I - v[c] * v[c]') * transpose(_close_physical(A, v, (_first_leg(A, c),))) / λ[c] for c in eachindex(v)])
    F = S * S'
    for _ in 1:40
        ΔF = T * F * T'
        F += ΔF
        T = T * T
        norm(ΔF) < 1.0e-13 * norm(F) && break
    end
    Gs = [_mean_over_turns(v[c] * v[c]' + weight * F[parts[c], parts[c]], A.legs[c]; gram = true) for c in eachindex(v)]
    return [G / tr(G) for G in Gs], v
end

# ----------------------------------------------------------------------------------------------------------------------
# BP of the two layers ρ(t) and ρ(β - t)
# ----------------------------------------------------------------------------------------------------------------------
_on_leg(X, R, M, c) = X.legs[c].metric .* M[c] .* R.legs[c].metric'
_swapped(R::RealPEPO) = permutedims(R.x, (2, 1, 3, 4, 5, 6, 7, 8))
# one site with the messages M on all legs but those in open: T[a1, a2, …; b1, b2, …] with a the legs of X and b those of R
function _two_layer_site(X, R, M, open)
    H = [k in open ? nothing : _on_leg(X, R, M, X.classes[k]) for k in 1:6]
    legs = [open...]
    closed = setdiff(1:6, legs)
    r = reshape(permutedims(_swapped(R), (legs .+ 2..., 1, 2, closed .+ 2...)), prod(length(R.legs[R.classes[k]]) for k in legs), :)
    if X isa RealPEPO
        y = permutedims(_apply_legs(X, H), (legs .+ 2..., 1, 2, closed .+ 2...))
        return reshape(y, :, size(r, 2)) * transpose(r)
    end
    # one choice of the open legs of the layer after the other, so that we never reorder the whole result
    sorted, d, n = sort(legs), _physical(X), [size(X.A.x, k + 2) for k in 1:6]
    columns = _layer_columns(X, H, sorted, closed; excited = LAYER_EXCITED_BP)
    T = zeros((X.n[k] for k in sorted)..., (n[k] for k in sorted)..., size(r, 1))
    for (j, l) in enumerate(CartesianIndices(Tuple(X.n[k] for k in sorted)))
        y = reshape(view(columns, :, j), d^2, prod(n[sorted]), :)
        T[l, ntuple(_ -> Colon(), length(sorted) + 1)...] = reshape(reshape(permutedims(y, (2, 1, 3)), size(y, 2), :) * transpose(r), n[sorted]..., :)
    end
    # every leg of X is (direction of the layer, direction of A)
    no = length(legs)
    order = reduce((a, b) -> (a..., b...), [(findfirst(==(k), sorted), no + findfirst(==(k), sorted)) for k in legs])
    return reshape(permutedims(T, (order..., 2no + 1)), :, size(r, 1))
end

function _two_layer_messages(X, R, M; tol, maxiter = 3000, mixing = true)
    Q = [(_message_part(X.legs[c]), _message_part(R.legs[c])) for c in eachindex(M)]
    allowed(N, c) = ((A, B) = Q[c]; A * N * B' + (I - A) * N * (I - B)')
    unpack(z) = (n = cumsum([0; length.(M)]); [normalize(reshape(z[n[c]+1:n[c+1]], size(M[c]))) for c in eachindex(M)])
    history, steps, ϵ, it = Vector{Float64}[], Vector{Float64}[], Inf, 0
    while ϵ > tol && it < maxiter
        it += 1
        N = [(z = normalize(allowed(_two_layer_site(X, R, M, (_first_leg(X, c),)), c)); dot(z, M[c]) < 0 ? -z : z) for c in eachindex(M)]
        new, old = reduce(vcat, vec.(N)), reduce(vcat, vec.(M))
        ϵ = norm(new - old)
        M = N
        # Anderson mixing of the last iterations, once we are close
        if !mixing || ϵ > 1.0e-3
            empty!(history), empty!(steps)
        else
            push!(history, new), push!(steps, new - old)
            length(history) > 6 && (popfirst!(history), popfirst!(steps))
        end
        if length(history) > 2 && ϵ > tol
            Δs = reduce(hcat, steps[1:end-1]) .- steps[end]
            Δh = reduce(hcat, history[1:end-1]) .- history[end]
            step = Δh * (pinv(Δs; rtol = 1.0e-8) * steps[end])
            norm(step) < 0.5 && (M = unpack(history[end] - step))
        end
    end
    mixing && ϵ > tol && @warn "FinalEnvTruncation: the messages did not converge (ϵ = $ϵ)"
    return M
end

# All loops of these lengths through one bond that do not cross themselves, for every class of bonds: (sites, number of loops). For every site of the loop we have its two legs in the loop, with the same
# two legs for all sites that are equal by symmetry: in a cube (1, 2) for a corner and (1, 4) for a site where the loop goes straight on.
function _loop_shapes(lengths, classes)
    steps = [(0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 0, -1), (0, -1, 0), (-1, 0, 0)]
    back(k) = mod1(k + 3, 6)
    kind((a, b)) = (classes[a], classes[b], b == back(a))
    pairs = [(a, b) for a in 1:6 for b in 1:6 if a != b]
    site(a, b) = pairs[findfirst(p -> kind(p) == kind((a, b)), pairs)]
    return map(1:maximum(classes)) do c
        shapes = Dict{Vector{NTuple{2,Int}},Int}()
        function walk(path, points, L)
            if length(path) == L
                sites = [site(back(path[i]), path[mod1(i + 1, L)]) for i in 1:L]
                points[end] == (0, 0, 0) && (shapes[sites] = get(shapes, sites, 0) + 1)
                return
            end
            for k in 1:6
                point = points[end] .+ steps[k]
                closes = length(path) == L - 1 && point == (0, 0, 0)
                sum(abs, point) < L - length(path) && (closes || !(point in points)) && walk([path; k], [points; point], L)
            end
        end
        first_step = findfirst(==(c), classes)
        foreach(L -> walk([first_step], [(0, 0, 0), steps[first_step]], L), lengths)
        sort([(sites, n) for (sites, n) in shapes])
    end
end
# The product of the sites of a loop, site(s) with the bond after it, metric[c] of the bonds of class c
_loop_product(sites, site, metric, classes) = foldl((a, s) -> a * Diagonal(metric[classes[s[1]]]) * site(s), sites[2:end]; init = site(sites[1]))

# The bond matrices of the cut of X with the messages M: BP and the loops through the bond (shapes of _loop_shapes), with the BP messages around them
function _bond_matrices(X, R, M, shapes)
    nc, classes = _nclasses(X), X.classes
    G = [M[c] * Diagonal(R.legs[c].metric) * M[c]' for c in 1:nc]
    η = [kron(R.legs[c].metric, X.legs[c].metric) for c in 1:nc]
    m = vec.(M)
    bond = [dot(m[c], η[c] .* m[c]) for c in 1:nc]
    Π = [I - m[c] * (η[c] .* m[c])' / bond[c] for c in 1:nc]                          # without the direction of the message
    sites = Dict{NTuple{2,Int},Matrix{Float64}}()
    site(s) = get!(sites, s) do
        a, b = classes[s[1]], classes[s[2]]
        n1, n2, q1, q2 = size(M[a], 1), size(M[b], 1), size(M[a], 2), size(M[b], 2)
        T = reshape(permutedims(reshape(_two_layer_site(X, R, M, s), n1, n2, q1, q2), (1, 3, 2, 4)), n1 * q1, n2 * q2)
        a == b && (T = (T + T') / 2)
        Π[a] * T * Π[b]' * bond[b] / dot(η[a] .* m[a], T * (η[b] .* m[b]))
    end
    for c in 1:nc
        isempty(shapes[c]) && continue
        n, q = size(M[c])
        E = reshape(sum(k * _loop_product(sites, site, η, classes) for (sites, k) in shapes[c]), n, q, n, q)
        g = sum(R.legs[c].metric[b] * E[:, b, :, b] for b in 1:q)
        G[c] += bond[c] * (g + g') / 2
    end
    return [_mean_over_turns(G[c], X.legs[c]; gram = false) for c in 1:nc]
end

# The free energy of the loops of the trace with the BP messages v around them
function _loop_free_energy(A::RealPEPO, v, shapes)
    classes, η = A.classes, [s.metric for s in A.legs]
    bond = [dot(v[c], η[c] .* v[c]) for c in eachindex(v)]
    Π = [I - v[c] * (η[c] .* v[c])' / bond[c] for c in eachindex(v)]
    sites = Dict{NTuple{2,Int},Matrix{Float64}}()
    site(s) = get!(sites, s) do
        a, b = classes[s[1]], classes[s[2]]
        T = _close_trace(A, v, minmax(s...))
        s[1] > s[2] && (T = permutedims(T))
        a == b && (T = (T + T') / 2)
        Π[a] * T * Π[b]' * bond[b] / dot(η[a] .* v[a], T * (η[b] .* v[b]))
    end
    # every loop goes through as many bonds as it has sites, and a site has count(classes .== c) / 2 bonds of class c
    return sum(count(==(c), classes) / 2 * k / length(s) * tr(_loop_product(s, site, η, classes) * Diagonal(η[c])) for c in eachindex(v) for (s, k) in shapes[c]; init = 0.0)
end

# |⟨op⟩| of BP + loops for every operator: the derivative of the free energy with a small field, in the direction of the order of BP (without a field of the model both directions are solutions)
function _loop_observables(A::RealPEPO, ops, shapes; h = 2.0e-3)
    v = _trace_messages(A)
    zero_field = _free_energy(A, v) + _loop_free_energy(A, v, shapes)
    values, _ = _trace_observables(A, ops)
    return map(ops, values) do op, value
        s = value < 0 ? -1 : 1
        f(h) = (X = _local_terms(A, 1.0, s * h * op); u = _trace_messages(X; start = v); _free_energy(X, u) + _loop_free_energy(X, u, shapes))
        (-3zero_field + 4f(h) - f(2h)) / 2h
    end
end

# ----------------------------------------------------------------------------------------------------------------------
# The cuts
# ----------------------------------------------------------------------------------------------------------------------
# at most D directions of the sorted weights w, and never a part of a group with equal weights
function _whole_groups(w, D)
    D >= length(w) && return length(w)
    k = D
    while k > 1 && w[k+1] > 0.93 * w[k]
        k -= 1
    end
    return k
end
# The directions with the largest weights of G, in every block of equal signs: response = true for the positive G of _uniform_grams (as _bp_projector), false for the largest |eigenvalues|.
# split, for the last cut: exactly D directions, first the leading one and the leading group with an odd number of operators (for a complex PEPO only these give a real trace); of a group that does not fit
# we keep the directions that are even under the flip
function _final_projector(G, D, s::LegSymmetry; response, split = false)
    P, w = zeros(length(s), 0), Float64[]
    for b in _blocks(s)
        if response
            root, inverse = _sqrt_pinv(G[b, b])
            dec = svd(root * root')
            V, weights = inverse * dec.U * Diagonal(sqrt.(dec.S)), dec.S
        else
            weights, V = eigen(Symmetric(G[b, b]))
        end
        p = zeros(length(s), length(b))
        p[b, :] = V
        P, w = hcat(P, p), vcat(w, abs.(weights) * (split && s.flip[b[1]] < 0 ? 1 - 1.0e-6 : 1.0))
    end
    order = sortperm(w; rev = true)
    split || return P[:, order[1:_whole_groups(w[order], D)]]
    odd = filter(i -> _cut_leg(s, P[:, [i]]).odd[1] < 0, order)
    isempty(odd) || (order = unique([order[1]; filter(i -> w[i] > 0.93 * w[odd[1]], odd); order]))
    return P[:, order[1:min(D, end)]]
end

# ⟨op⟩ of BP of the two layers for every operator at the time of the cut, with op on the upper or the lower physical leg of X (the mean of both), and the free energy
function _two_layer_observables(X, R, M, ops)
    d = _physical(X)
    bond = [_on_leg(X, R, M, c) for c in eachindex(M)]
    y, r = reshape(_apply_legs(X, [bond[c] for c in X.classes]), d, d, :), reshape(_swapped(R), d, d, :)
    upper = sum(y[:, j, :] * r[:, j, :]' for j in 1:d)
    lower = sum(y[i, :, :] * r[i, :, :]' for i in 1:d)
    return [(dot(op, upper) / tr(upper) + dot(op, lower) / tr(lower)) / 2 for op in ops], log(abs(tr(upper))) - sum(log(abs(dot(M[c], bond[c]))) for c in X.classes[1:3])
end

# A factor on all directions of the legs but the first one, and a field on the physical legs (half of it on both)
function _local_terms(A::RealPEPO, factor, field)
    x = foldl((x, k) -> _apply_leg(x, Matrix(Diagonal([1.0; fill(factor, size(x, k) - 1)])), k), 3:8; init = A.x)
    F = exp(field / 2)
    return RealPEPO(reshape(kron(transpose(F), F) * reshape(x, size(x, 1)^2, :), size(x)), A.legs, A.classes)
end

# The factor e^{c[1]} and the field c[2]·ops[2] for a PEPO after a cut, so that observables(c) are those before the cut (target). ops: the order parameter and, if there is one, a second observable.
# Newton steps, with the derivatives J corrected at every new point (Broyden). Returns c, the difference that is left, and J, the start for the next time step
function _keep_observables(observables, target, J = nothing; tol, maxiter)
    kept = [i for i in eachindex(target) if i > 1 || abs(target[1]) > SMALLEST_ORDER]
    c = zeros(length(target))
    isempty(kept) && return c, 0.0, nothing
    difference(c) = observables(c)[kept] - target[kept]
    r = r0 = difference(c)
    norm(r) < tol && return c, norm(r), J
    (J === nothing || size(J, 1) != length(kept)) && (J = reduce(hcat, [(difference(1.0e-3 * (eachindex(c) .== i)) - r) / 1.0e-3 for i in eachindex(c)]))
    best = (c, r)
    for _ in 1:maxiter
        step = -pinv(J; rtol = 1.0e-6) * r
        step *= min(1, 0.05 / norm(step))
        c += step
        new = difference(c)
        J += (new - r - J * step) * step' / dot(step, step)
        r = new
        norm(r) < norm(best[2]) && (best = (c, r))
        norm(r) < tol && break
    end
    return norm(best[2]) < norm(r0) ? (best[1], norm(best[2]), J) : (zeros(length(target)), norm(r0), nothing)
end
_field(ops, c) = length(ops) > 1 ? c[2] * ops[2] : zero(ops[1])

# ----------------------------------------------------------------------------------------------------------------------
# The evolution
# ----------------------------------------------------------------------------------------------------------------------
_identity_pepo(d, L::RealPEPO) = RealPEPO(reshape(Matrix(1.0I, d, d), d, d, 1, 1, 1, 1, 1, 1), [_no_symmetry() for _ in L.legs], L.classes)

# One time step of the first evolution: A (nothing: the identity) times the layer L, cut to D_first with BP of the trace of this product. v: the messages of the previous step (nothing: a new start).
# Returns the new PEPO of norm 1, the logarithm of the norm, the projectors and the messages
function _first_step(A, L::RealPEPO, v, alg)
    X = A === nothing ? L : _layer_product(A, L)
    if all(length.(X.legs) .<= alg.D_first)
        B, scale = _normalized(A === nothing ? L : _stack(A, L))
        return B, scale, [Matrix(1.0I, length(s), length(s)) for s in X.legs], nothing
    end
    start = v === nothing ? nothing : [normalize(kron(v[c], [1.0; fill(1.0e-3, length(L.legs[c]) - 1)]) .+ 1.0e-6) for c in eachindex(v)]
    Gs, u = _uniform_grams(X, alg.weight; start)
    P = [_final_projector(Gs[c], alg.D_first, X.legs[c]; response = true) for c in eachindex(Gs)]
    B, scale = _normalized(_cut(X, P))
    return B, scale, P, [normalize(P[c]' * (X.legs[c].metric .* u[c]) .* B.legs[c].metric) for c in eachindex(P)]
end

# The first evolution: ρ(k·Δβ), the logarithm of its norm and the projectors of step k for k = 1, …, n, from the PEPO L of one time step
function _first_evolution(L::RealPEPO, n, alg)
    A, v, log_scale = nothing, nothing, 0.0
    As, Ps, log_scales, messages, seconds, t0 = RealPEPO[], Vector{Matrix{Float64}}[], Float64[], Any[], Float64[], time()
    for _ in 1:n
        A, scale, P, v = _first_step(A, L, v, alg)
        log_scale += scale
        push!(As, A), push!(Ps, P), push!(log_scales, log_scale), push!(messages, v), push!(seconds, time() - t0)
    end
    return (; As, Ps, log_scales, messages, seconds)
end

# The second evolution to one β = (rest) + n·Δβ: A0 is the PEPO of the rest (nothing: β is a multiple of Δβ). After every cut a factor (and a field) keeps the observables ops of BP.
# Returns the PEPO of norm 1 and the logarithm of its norm
function _second_evolution(A0, L::RealPEPO, n, run, ops, alg)
    A, log_scale = A0 === nothing ? (nothing, 0.0) : _normalized(A0)
    shapes = _loop_shapes(alg.loops, L.classes)
    M = J = nothing
    for k in 1:n
        if A === nothing || all(length.(A.legs) .* length.(L.legs) .<= alg.D)
            A, scale = _normalized(A === nothing ? L : _stack(A, L))
            log_scale += scale
            continue
        end
        X = _layer_product(A, L)
        R = k < n ? run.As[n-k] : _identity_pepo(_physical(X), L)
        if M === nothing
            u, w = _trace_messages(X), _trace_messages(R)
            start = [normalize((u[c] * w[c]' + 0.02 * randn(Random.Xoshiro(1), length(u[c]), length(w[c]))) .* (X.legs[c].keep .* R.legs[c].keep' .> 0)) for c in eachindex(u)]
            start = _two_layer_messages(X, R, start; tol = 1.0e-6, maxiter = 60, mixing = false)
        else
            # ρ(β - t) had one layer more in the previous step: its projector gives that layer back, and now it belongs to ρ(t)
            start = map(eachindex(M)) do c
                T = reshape(M[c] * pinv(run.Ps[n-k+1][c]), size(M[c], 1), length(L.legs[c]), length(R.legs[c]))
                normalize(reshape(permutedims(T, (2, 1, 3)), length(X.legs[c]), length(R.legs[c])))
            end
        end
        M = _two_layer_messages(X, R, start; alg.tol)
        target, f = _two_layer_observables(X, R, M, ops)
        Gs = _bond_matrices(X, R, M, shapes)
        P = [_final_projector(Gs[c], alg.D, X.legs[c]; response = false) for c in eachindex(Gs)]
        B, _ = _normalized(_cut(X, P))
        M = [normalize(P[c]' * M[c]) for c in eachindex(M)]
        f_cut, c_last = f, nothing
        function observables(c)
            Y = _local_terms(B, exp(c[1]), _field(ops, c))
            M = _two_layer_messages(Y, R, M; alg.tol)
            values, f_cut = _two_layer_observables(Y, R, M, ops)
            c_last = c
            return values
        end
        c, _, J = _keep_observables(observables, target, J; alg.tol, maxiter = 4)
        c == c_last || observables(c)
        A, scale = _normalized(_local_terms(B, exp(c[1]), _field(ops, c)))
        # the free energy of BP also stays the same
        log_scale += f - f_cut + scale
    end
    return A, log_scale
end

# The PEPOs at all betas with bond dimension D_CE. layer(dβ) is the PEPO of one time step, of small bond dimension, and rot its rot_invariance. A β that is not a multiple of dbeta starts with the smaller step.
# ops: the operator of the order parameter and, if there is one, a second one: the cuts keep both. octant: the last cut takes its directions from the octant instead of BP. seconds gets the time of every β,
# the first evolution up to this β and its own second evolution, cut_seconds that of the last cuts, and first_seconds that of the first evolution alone.
function evolve_final(layer, betas, dbeta, D_CE, alg::FinalEnvTruncation; rot = true, ops, octant = false, seconds = Float64[], cut_seconds = Float64[], first_seconds = Float64[])
    steps = [(n = floor(Int, β / dbeta + 1.0e-6); (n, β - n * dbeta)) for β in betas]
    # one BLAS thread: matrix products with more threads in several tasks at the same time can give wrong numbers
    blas_threads = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    O = layer(dbeta)
    L = _real_pepo(O, alg, rot)
    shapes = _loop_shapes(alg.last_loops, L.classes)
    run = _first_evolution(L, maximum(first, steps), alg)
    rests = [rest > 1.0e-9 ? _real_pepo(layer(rest), alg, rot) : nothing for (_, rest) in steps]
    # the second evolutions do not depend on each other: one thread for every β
    evolved, times = Vector{Any}(undef, length(steps)), zeros(length(steps))
    @sync for i in sortperm(first.(steps); rev = true)
        Threads.@spawn begin
            t0 = time()
            evolved[i] = _second_evolution(rests[i], L, steps[i][1], run, ops, alg)
            times[i] = time() - t0
        end
    end
    shared = [run.seconds[n] for (n, _) in steps]
    append!(first_seconds, shared)
    append!(seconds, times .+ shared)
    pepos = map(evolved) do (A, log_scale)
        t0 = time()
        B, scale = _last_cut(A, D_CE, ops, shapes, octant ? _octant_bond_matrices(_to_tensormap(A, O), A, D_CE, alg) : _trace_bond_matrices(A, alg), alg)
        push!(cut_seconds, time() - t0)
        exp(log_scale + scale) * _to_tensormap(B, O)
    end
    BLAS.set_num_threads(blas_threads)
    return pepos
end

# BP(t), the PEPOs at all betas from the first evolution alone: every cut of ρ(t) uses BP of Tr(ρ(t)) and not of the final β, so one evolution gives all β. D_first of alg is its bond dimension.
# The last cut to D_CE, with its factor, is the one of evolve_final. A β that is not a multiple of dbeta ends with the smaller step. The other arguments are as in evolve_final.
function evolve_first(layer, betas, dbeta, D_CE, alg::FinalEnvTruncation; rot = true, ops, octant = false, seconds = Float64[], cut_seconds = Float64[])
    steps = [(n = floor(Int, β / dbeta + 1.0e-6); (n, β - n * dbeta)) for β in betas]
    # one BLAS thread, as in evolve_final
    blas_threads = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    O = layer(dbeta)
    L = _real_pepo(O, alg, rot)
    shapes = _loop_shapes(alg.last_loops, L.classes)
    run = _first_evolution(L, maximum(first, steps), alg)
    pepos = map(steps) do (n, rest)
        t0 = time()
        A, log_scale = n == 0 ? (nothing, 0.0) : (run.As[n], run.log_scales[n])
        if rest > 1.0e-9
            A, scale, _, _ = _first_step(A, _real_pepo(layer(rest), alg, rot), n == 0 ? nothing : run.messages[n], alg)
            log_scale += scale
        end
        push!(seconds, (n == 0 ? 0.0 : run.seconds[n]) + time() - t0)
        t0 = time()
        B, scale = _last_cut(A, D_CE, ops, shapes, octant ? _octant_bond_matrices(_to_tensormap(A, O), A, D_CE, alg) : _trace_bond_matrices(A, alg), alg)
        push!(cut_seconds, time() - t0)
        exp(log_scale + scale) * _to_tensormap(B, O)
    end
    BLAS.set_num_threads(blas_threads)
    return pepos
end

# The last cut to D_CE with the bond matrices Gs, with the same factor and field, but now BP + loops gives the same observables as before the cut. Returns the PEPO and the logarithm of the factor that
# keeps the free energy of BP
function _last_cut(A::RealPEPO, D_CE, ops, shapes, Gs, alg)
    B, _ = _normalized(_cut(A, [_final_projector(G, D_CE, s; response = _nclasses(A) == 1, split = true) for (G, s) in zip(Gs, A.legs)]))
    values, f = _trace_observables(A, ops)
    tuned(c) = _local_terms(B, exp(c[1]), _field(ops, c))
    target = _loop_observables(A, ops, shapes)
    if target[1] < abs(values[1]) / 2
        # next to the transition of BP the loops are not a small correction, and then we only use BP
        shapes = empty.(shapes)
        target = _loop_observables(A, ops, shapes)
    end
    c, left, _ = _keep_observables(c -> _loop_observables(tuned(c), ops, shapes), target; tol = 1.0e-7, maxiter = 20)
    left < 1.0e-4 || @warn "FinalEnvTruncation: the last cut changes the observables by $left"
    B = tuned(c)
    return B, f - last(_trace_observables(B, ops))
end
# The bond matrices of the last cut: the uniform response of BP, or for two kinds of legs those of the trace, because there the response is worse
function _trace_bond_matrices(A, alg)
    _nclasses(A) == 1 && return first(_uniform_grams(A, alg.weight))
    M = [reshape(u, :, 1) for u in _trace_messages(A)]
    return _bond_matrices(A, _identity_pepo(_physical(A), A), M, _loop_shapes(alg.loops, A.classes))
end
# The mean of the traced PEPO o[U, N, E, D, S, W] over the 48 rotations and reflections of the cube: the octant needs this symmetry exactly, also after rounding errors
function _cube_average(o)
    all(isfinite, o) || error("FinalEnvTruncation: the PEPO before the last cut has elements that are not finite")
    perms = [(1, 2, 3, 4, 5, 6)]
    for p in perms, g in ((2, 1, 3, 5, 4, 6), (3, 2, 1, 6, 5, 4), (4, 2, 3, 1, 5, 6))
        q = Tuple(p[i] for i in g)
        q in perms || push!(perms, q)
    end
    mean = sum(p -> permutedims(o, p), perms) / length(perms)
    change = norm(mean - o) / norm(o)
    change < 1.0e-8 || @warn "FinalEnvTruncation: the PEPO before the last cut does not have the symmetry of the cube (relative difference $change)"
    return mean
end
# The same from the octant, which sees more of the lattice than BP. T is the PEPO as a tensor of the package, real and with cube symmetry
function _octant_bond_matrices(T, A, D, alg)
    @tensor o[-1 -2 -3 -4 -5 -6] := twist(T, 2)[1 1; -1 -2 -3 -4 -5 -6]
    traced = flip(permute(o / norm(T), ((), (1, 2, 3, 4, 5, 6))), [4 5 6])
    E, its, ϵ = octant_bond_matrix(TensorMap(_cube_average(convert(Array, traced)), space(traced)), OctantEnvTruncation(D; alg.flip))
    ϵ > 1.0e-6 && @warn "FinalEnvTruncation: the environment of the octant is not converged after $its iterations (ϵ = $ϵ)"
    return [_mean_over_turns(E, A.legs[1]; gram = true)]
end
