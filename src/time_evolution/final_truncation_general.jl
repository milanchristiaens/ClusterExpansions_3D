# The evolution of final_truncation.jl (every cut uses the environment at the final β) for the other models: complex PEPOs, two kinds of legs (layered models), more directions in the PEPO of one time step,
# and order parameters that can point in any direction. We write every leg in directions that are real or imaginary and even or odd under the flip, and average the bond matrix over the rotations of the order.
# The product of ρ(t) with the layer of one time step is never made: we only contract with it, so a larger D fits in memory.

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

# D: directions kept in the evolution (fewer when the cut would split directions that belong together); flip, keep, turn, turn2: the one-site operators of the symmetries of LegSymmetry;
# spin: the odd directions are all but the first one, otherwise those of the flip; loops and sources as in FinalEnvTruncation
struct GeneralEnvTruncation
    D::Int
    flip::Matrix
    keep::Union{Nothing,Matrix}
    turn::Union{Nothing,Matrix}
    turn2::Union{Nothing,Matrix}
    spin::Bool
    weight::Float64
    loops::Vector{Tuple{Vector{Bool},Int}}
    sources::Vector{Matrix{Float64}}
    tol::Float64
end
GeneralEnvTruncation(D::Int; flip, keep = nothing, turn = nothing, turn2 = nothing, spin = false, weight = 1.0e-4, loops = [4], sources = Matrix{Float64}[], tol = 1.0e-6) =
    GeneralEnvTruncation(D, flip, keep, turn, turn2, spin, weight, reduce(vcat, _loop_shapes.(loops); init = Tuple{Vector{Bool},Int}[]), sources, tol)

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
function _real_pepo(O, alg::GeneralEnvTruncation, rot)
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
    norm(imag(z)) < 1.0e-6 * norm(z) || @warn "GeneralEnvTruncation: the PEPO of one time step has no real form, imaginary part $(norm(imag(z)) / norm(z))"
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
    ok || @warn "GeneralEnvTruncation: no stable BP solution of the trace"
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
    mixing && ϵ > tol && @warn "GeneralEnvTruncation: the messages did not converge (ϵ = $ϵ)"
    return M
end

# The classes of the squares through a bond of class c in a layered model: the other class, the legs of a corner between both, and the number of squares
const LAYER_SQUARES = [(1, 2, (1, 2), 4), (2, 2, (2, 3), 2), (2, 1, (2, 1), 2)]
# The bond matrices of the cut of X with the messages M: BP and the loops through the bond (for two kinds of legs only the squares)
function _general_bond_matrices(X, R, M, alg)
    nc = _nclasses(X)
    G = [M[c] * Diagonal(R.legs[c].metric) * M[c]' for c in 1:nc]
    if !isempty(alg.loops)
        η = [kron(R.legs[c].metric, X.legs[c].metric) for c in 1:nc]
        m = vec.(M)
        bond = [dot(m[c], η[c] .* m[c]) for c in 1:nc]
        Π = [I - m[c] * (η[c] .* m[c])' / bond[c] for c in 1:nc]                      # without the direction of the message
        function site(legs, c1, c2)
            n1, n2, q1, q2 = size(M[c1], 1), size(M[c2], 1), size(M[c1], 2), size(M[c2], 2)
            T = reshape(permutedims(reshape(_two_layer_site(X, R, M, legs), n1, n2, q1, q2), (1, 3, 2, 4)), n1 * q1, n2 * q2)
            c1 == c2 && (T = (T + T') / 2)
            return Π[c1] * T * Π[c2]' / dot(η[c1] .* m[c1], T * (η[c2] .* m[c2]))
        end
        function close_loop(c, E)
            n, q = size(M[c])
            E = reshape(E, n, q, n, q)
            g = sum(R.legs[c].metric[b] * E[:, b, :, b] for b in 1:q)
            return (g + g') / 2
        end
        if nc == 1
            t = Dict(true => site((1, 2), 1, 1) * bond[1])
            any(turns -> !all(turns), first.(alg.loops)) && (t[false] = site((1, 4), 1, 1) * bond[1])
            E = sum(n * foldl((a, turn) -> a * Diagonal(η[1]) * t[turn], turns[2:end]; init = t[turns[1]]) for (turns, n) in alg.loops)
            G[1] += bond[1] * close_loop(1, E)
        else
            for (c, c2, legs, n) in LAYER_SQUARES
                corner = site(legs, c, c2)
                half = corner * Diagonal(η[c2]) * transpose(corner)
                G[c] += n * bond[c]^3 * bond[c2]^2 * close_loop(c, half * Diagonal(η[c]) * half)
            end
        end
    end
    return [_mean_over_turns(G[c], X.legs[c]; gram = false) for c in 1:nc]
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
function _general_projector(G, D, s::LegSymmetry; response, split = false)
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

# As _corrections of final_truncation.jl: a factor 1 + c[1] for the odd directions of every bond, and with a second source a field c[2] with this operator
function _general_corrections(X, R, M, P, alg)
    d, metric, odd = _physical(X), X.legs[1].metric, _cut_leg(X.legs[1], P).odd .< 0
    metric_cut = _cut_leg(X.legs[1], P).metric
    field = length(alg.sources) > 1
    function weights(source, h)
        Rh = RealPEPO(reshape(exp(h * source) * reshape(R.x, d, :), size(R.x)), R.legs, R.classes)
        Mh = _two_layer_messages(X, Rh, M; tol = 1.0e-2 * alg.tol)
        G = _general_bond_matrices(X, Rh, Mh, alg)[1]
        bond = dot(Mh[1], _on_leg(X, Rh, Mh, 1))
        kept = metric_cut .* diagview(P' * G * P)
        value = field ? _mean_value(_apply_legs(X, fill(_on_leg(X, Rh, Mh, 1), 6)), Rh.x, alg.sources[2]) : 0.0
        return [3 * (dot(metric, diagview(G)) - sum(kept)) / bond, 3 * sum(kept[odd]) / bond, value]
    end
    δ = [(weights(source, SOURCE_STRENGTH) - weights(source, -SOURCE_STRENGTH)) / 2SOURCE_STRENGTH for source in alg.sources]
    # without order nothing changes with this source, and then there is no correction
    field || return [abs(δ[1][2]) > 1.0e-4 ? δ[1][1] / δ[1][2] : 0.0, 0.0]
    return pinv([δ[1][2] δ[1][3]; δ[2][2] δ[2][3]]; rtol = 1.0e-3) * [δ[1][1], δ[2][1]]
end
# ⟨op⟩ with op on the upper or the lower physical leg of the site y (the mean of both)
function _mean_value(y, r, op)
    d = size(y, 1)
    y, r = reshape(y, d, d, :), reshape(permutedims(r, (2, 1, 3, 4, 5, 6, 7, 8)), d, d, :)
    upper = sum(y[:, j, :] * r[:, j, :]' for j in 1:d)
    lower = sum(y[i, :, :] * r[i, :, :]' for i in 1:d)
    return (dot(op, upper) / tr(upper) + dot(op, lower) / tr(lower)) / 2
end

# a factor on the chosen directions of all legs and a field on both physical legs
function _local_terms(A::RealPEPO, factor, chosen, field)
    x = foldl((x, k) -> _apply_leg(x, Matrix(Diagonal([c ? factor : 1.0 for c in chosen(A.legs[A.classes[k-2]])])), k), 3:8; init = A.x)
    F = exp(field / 2)
    return RealPEPO(reshape(kron(transpose(F), F) * reshape(x, size(x, 1)^2, :), size(x)), A.legs, A.classes)
end

# ----------------------------------------------------------------------------------------------------------------------
# The evolution
# ----------------------------------------------------------------------------------------------------------------------
_identity_pepo(d, L::RealPEPO) = RealPEPO(reshape(Matrix(1.0I, d, d), d, d, 1, 1, 1, 1, 1, 1), [_no_symmetry() for _ in L.legs], L.classes)

# As _first_evolution: ρ(k·Δβ) and the projectors of step k for k = 1, …, n
function _first_general_evolution(L::RealPEPO, n, alg)
    A, v = L, nothing
    As, Ps, seconds, t0 = RealPEPO[], Vector{Matrix{Float64}}[], Float64[], time()
    for k in 1:n
        X = k == 1 ? L : _layer_product(A, L)
        if all(length.(X.legs) .<= alg.D)
            A, _ = _normalized(k == 1 ? L : _stack(A, L))
            v = nothing
            P = [Matrix(1.0I, length(s), length(s)) for s in X.legs]
        else
            start = v === nothing ? nothing : [normalize(kron(v[c], [1.0; fill(1.0e-3, length(L.legs[c]) - 1)]) .+ 1.0e-6) for c in eachindex(v)]
            Gs, u = _uniform_grams(X, alg.weight; start)
            P = [_general_projector(Gs[c], alg.D, X.legs[c]; response = true) for c in eachindex(Gs)]
            A, _ = _normalized(_cut(X, P))
            v = [normalize(P[c]' * (X.legs[c].metric .* u[c]) .* A.legs[c].metric) for c in eachindex(P)]
        end
        push!(As, A), push!(Ps, P), push!(seconds, time() - t0)
    end
    return (; As, Ps, seconds)
end

# As _second_evolution: the evolution to one β = (rest) + n·Δβ, A0 is the PEPO of the rest (nothing: β is a multiple of Δβ). Returns the PEPO of norm 1 and the logarithm of its norm
function _second_general_evolution(A0, L::RealPEPO, n, run, alg)
    A, log_scale = A0 === nothing ? (nothing, 0.0) : _normalized(A0)
    M, c = nothing, zeros(2)
    corrected = !isempty(alg.sources)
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
        Gs = _general_bond_matrices(X, R, M, alg)
        P = [_general_projector(Gs[c], alg.D, X.legs[c]; response = false) for c in eachindex(Gs)]
        A = _cut(X, P)
        if corrected
            (iszero(c) || k % CORRECTION_EVERY == 0 || n - k < CORRECTION_EVERY) && (c = _general_corrections(X, R, M, P[1], alg))
            A = _local_terms(A, 1 + c[1] / 2, s -> s.odd .< 0, c[2] * last(alg.sources))
        end
        A, scale = _normalized(A)
        log_scale += scale
        M = [P[c]' * M[c] for c in eachindex(M)]
    end
    return A, log_scale
end

# The PEPOs at all betas with bond dimension D_CE, as evolve_final. layer(dβ) is the PEPO of one time step, rot its rot_invariance. order: the operator of the order parameter, conserved: a second observable
# that the last cut must keep (nothing: only the order parameter). cut_seconds gets the time of the last cuts
function evolve_final_general(layer, betas, dbeta, D_CE, alg::GeneralEnvTruncation; rot = true, order, conserved = nothing, seconds = Float64[], cut_seconds = Float64[])
    steps = [(n = floor(Int, β / dbeta + 1.0e-6); (n, β - n * dbeta)) for β in betas]
    O = layer(dbeta)
    L = _real_pepo(O, alg, rot)
    run = _first_general_evolution(L, maximum(first, steps), alg)
    return map(steps) do (n, rest)
        t0 = time()
        A, log_scale = _second_general_evolution(rest > 1.0e-9 ? _real_pepo(layer(rest), alg, rot) : nothing, L, n, run, alg)
        push!(seconds, time() - t0 + run.seconds[n])
        t0 = time()
        B, scale = _last_cut(A, D_CE, order, conserved, alg)
        push!(cut_seconds, time() - t0)
        T = _to_tensormap(B, O)
        exp(log_scale + scale) * T
    end
end

# The last cut to D_CE. The legs that we keep then get one factor, and the physical legs a field with the conserved operator, so that BP gives the same observables as before the cut.
# Returns the PEPO and the logarithm of the factor that keeps the free energy of BP
function _last_cut(A::RealPEPO, D_CE, order, conserved, alg)
    if _nclasses(A) == 1
        Gs, _ = _uniform_grams(A, alg.weight)
        P = [_general_projector(Gs[1], D_CE, A.legs[1]; response = true, split = true)]
    else
        M = [reshape(u, :, 1) for u in _trace_messages(A)]
        Gs = _general_bond_matrices(A, _identity_pepo(_physical(A), A), M, alg)
        P = [_general_projector(Gs[c], D_CE, A.legs[c]; response = false) for c in eachindex(Gs)]
    end
    B, _ = _normalized(_cut(A, P))
    ops = conserved === nothing ? [order] : [order, conserved]
    target, f = _trace_observables(A, ops)
    zero_field = zero(ops[end])
    tuned(c) = _local_terms(B, exp(c[1]), s -> (1:length(s)) .> 1, conserved === nothing ? zero_field : c[2] * conserved)
    if _nclasses(A) == 1
        difference(c) = abs.(_trace_observables(tuned(c), ops)[1]) - abs.(target)
        c = zeros(length(ops))
        r = difference(c)
        for _ in 1:12
            norm(r) < 1.0e-8 && break
            J = reduce(hcat, [(difference(c + 1.0e-4 * (eachindex(c) .== i)) - r) / 1.0e-4 for i in eachindex(c)])
            step = -pinv(J; rtol = 1.0e-6) * r
            h = min(1, 0.1 / norm(step))
            while h > 1.0e-3 && norm(difference(c + h * step)) > norm(r)
                h /= 2
            end
            c += h * step
            r = difference(c)
        end
        norm(r) < 1.0e-4 || @warn "GeneralEnvTruncation: the last cut changes the observables of BP by $r"
        B = tuned(c)
    end
    return B, f - _trace_observables(B, ops)[2]
end
