# The PEPOs of all models: how we make them, save them and read them, and the start of the vbPEPS from the BP messages. The models are in models.jl.
# The PEPO files data/pepos/<model>/D<D_CE>_<method>_dbeta<Δβ>.jld2 are made by make_pepos.jl, so that all algorithms contract exactly the same PEPOs.
# Every tensor is stored as plain data (pack_tensor), because the BetterPEPSKit environment has another TensorKit version than ClusterExpansions.

# ======================================================================================================================
# Settings
# ======================================================================================================================
# χpeps of the random and power-method start states of the vbPEPS, only for the checks of the starts (the BP start needs nothing from the file)
const START_CHIPEPS = Dict("tfim_g0" => [2, 3, 4, 5, 6], "tfim_g4.5" => [5])
# power steps of these start states: 0 = the random tensor itself; many steps give an almost Z2-symmetric start (a saddle point of the cost)
const START_STEPS = [0, 1, 20]
const PSI0_SEED_BASE = 2000
# ======================================================================================================================

# ======================================================================================================================
# Making the PEPOs
# ======================================================================================================================
model_scalar(ce_alg) = ce_alg.T <: Complex ? ComplexF64 : Float64

# layer(Δβ) = the PEPO of ρ(Δβ) from the cluster expansion (every Δβ is made once); layer(0.0) is the identity
function time_layers(m)
    ce_alg, layers = model_ce(m), Dict{Float64, Any}()
    return dbeta -> get!(() -> ClusterExpansions.evolution_operator_cubic(ce_alg, dbeta; T_conv = model_scalar(ce_alg)), layers, dbeta)
end

# β = n dbeta + rest: the number of full time steps and one smaller last step (0 when β is a multiple of dbeta)
function time_steps(β, dbeta)
    n = floor(Int, β / dbeta + 1.0e-8)
    rest = round(β - n * dbeta; digits = 10)
    return n, rest > 1.0e-9 ? rest : 0.0
end

# Evolves O from β = 0 with the truncation alg; the PEPOs at all betas (increasing). The smaller last step of a β is not used for the next β. seconds gets the time from β = 0 to every β.
function evolve_pepos(m, betas, layer, alg; dbeta = m.dbeta, seconds = Float64[])
    step(O, dβ) = first(approximate_state((O, layer(dβ)), alg; rot_invariance = model_rot_invariance(m)))
    O, Os, n_now = layer(0.0), Any[], 0
    layer(dbeta)
    t0 = time()
    for β in betas
        n, rest = time_steps(β, dbeta)
        for _ in (n_now + 1):n
            O = step(O, dbeta)
        end
        n_now = n
        push!(Os, rest > 0 ? step(O, rest) : deepcopy(O))
        push!(seconds, time() - t0)
    end
    return Os
end

# ρ(β) from ρ(dbeta) by squaring (binary expansion of β / dbeta), truncated to D after every product
function double_pepo(m, β, layer, D; dbeta = m.dbeta)
    n, rest = time_steps(β, dbeta)
    A, R = layer(dbeta), rest > 0 ? layer(rest) : nothing
    product(X, Y) = first(approximate_state((X, Y), NoEnvTruncation(truncrank(D)); rot_invariance = model_rot_invariance(m)))
    while n > 0
        isodd(n) && (R = R === nothing ? A : product(R, A))
        n >>= 1
        n > 0 && (A = product(A, A))
    end
    return R
end

# the truncation of one time step of the methods local and steptrace (nothing for the others)
step_alg(m, method, D) = method == "local" ? NoEnvTruncation(truncrank(D)) :
                         base_method(method) == "steptrace" ? BPEnvTruncation(D; Dmid = max(m.D_evolve, D), weight = trace_weight(method)) : nothing

# The methods bp_t and bp_beta cut with an environment at every time step, back to D_beta, and once more to D_CE at the end. bp_t uses the environment at the current temperature, bp_beta that at the final β.
# The layer of one time step first goes to its D_layer largest directions (the others are of higher order in Δβ), so that the product with O stays small.
function step_env_pepos(m, method, betas, layer; evolve_s, cut_s, first_s = Float64[])
    small, rot, D = Dict{Float64, Any}(), model_rot_invariance(m), evolution_D(m, method)
    small_layer(dβ) = get!(() -> first(approximate_state((layer(dβ), layer(0.0)), NoEnvTruncation(truncrank(m.D_layer)); rot_invariance = rot)), small, dβ)
    alg = FinalEnvTruncation(D; D_first = min(D, max(m.D_beta, m.D_CE)), flip = flip_operator(m), order_symmetries(m)..., weight = UNIFORM_WEIGHT)
    method == "bp_t" && return evolve_first(small_layer, betas, m.dbeta, m.D_CE, alg; rot, ops = kept_operators(m), m.octant, seconds = evolve_s, cut_seconds = cut_s)
    return evolve_final(small_layer, betas, m.dbeta, m.D_CE, alg; rot, ops = kept_operators(m), octant = m.octant && !startswith(method, "bp_beta_bpcut"), seconds = evolve_s, cut_seconds = cut_s, first_seconds = first_s)
end
# the operators that the cuts of bp_beta keep: that of the order parameter and the second observable of the figures, if it is not the order parameter in another direction
function kept_operators(m)
    ops = [real(convert(Array, op)) for op in model_observables(m)]
    return m.kind === :ising ? ops : m.kind in (:bose_hubbard, :xy_field) ? reverse(ops) : ops[1:1]
end

# The single cut to D of the methods once, trace, local_bp and octant
function cut_pepo(m, O, method, D, one_layer)
    rot_invariance = model_rot_invariance(m)
    method == "once" && return first(approximate_state((O, one_layer), NoEnvTruncation(truncrank(D)); rot_invariance))
    if method == "octant"
        model_has_octant(m) || error("the method octant needs a real PEPO with cube symmetry, not $(m.name): use local_bp")
        return first(truncate_octant(O, OctantEnvTruncation(D; flip = flip_operator(m))))
    end
    base_method(method) in ("trace", "local_bp") || error("unknown method $method: use one of $(join(PEPO_METHODS, ", "))")
    flip = base_method(method) == "local_bp" ? flip_operator(m) : nothing
    return first(truncate_bp(O, BPEnvTruncation(D; weight = trace_weight(method), flip); rot_invariance))
end

# The cut of the method vbpeps, from the results of submit_check_imaginary_time_evolution.sh: the PEPO evolved at D_evolve (the file of local at D_CE = D_evolve) and the boundary PEPS of its vbPEPS run
# at (χenv, χpeps) = CE_DIMS. directions.csv gets the weight of the density matrix of one site of the boundary PEPS outside the D_CE directions of each cut.
const VBPEPS_CHECK = joinpath(@__DIR__, "..", "..", "data", "checks", "imaginary_time_evolution")
function cut_vbpeps(m, β; evolve_s = Float64[], cut_s = Float64[])
    model_has_octant(m) || error("the method vbpeps needs a real PEPO with cube symmetry, not $(m.name)")
    dims, D = get(ENV, "CE_DIMS", ""), m.D_CE
    isempty(dims) && error("the method vbpeps needs CE_DIMS, the chienv_chipeps of the vbPEPS run on the evolved PEPO")
    f = JLD2.load(joinpath(PEPO_DIR, m.name, "D$(m.D_evolve)_local_dbeta$(m.dbeta).jld2"))
    O = unpack_tensor(f["pepo3d"][pepo_index(f, β)])
    name = "$(m.name)_D$(m.D_evolve)_$(dims)_beta$β.jld2"
    states = [p for run in sort(readdir(joinpath(VBPEPS_CHECK, m.name); join = true)) for p in (joinpath(run, "states", name),) if isfile(p) && JLD2.load(p, "pepo") == "local_dbeta$(m.dbeta)"]
    isempty(states) && error("no vbPEPS state $name for Δβ $(m.dbeta) in $(joinpath(VBPEPS_CHECK, m.name)): run the reference first")
    ψ, t0 = JLD2.load(last(states), "psi"), time()
    Ocut, disc, ρ = truncate_boundary(O, ψ, D; flip = flip_operator(m))
    push!(cut_s, time() - t0)
    push!(evolve_s, haskey(f, "evolve_s") ? f["evolve_s"][pepo_index(f, β)] : NaN)
    outside(P) = (Q = Matrix(qr(P).Q); 1 - tr(Q' * ρ * Q))
    x = convert(Array, O)
    Gs, = ClusterExpansions._bp_uniform_grams(x / norm(x), BPEnvTruncation(D; weight = UNIFORM_WEIGHT, flip = flip_operator(m)); rot = true)
    P_uniform, P_octant = first(ClusterExpansions._bp_projector(transpose(Gs[1]), D)), first(ClusterExpansions.octant_projector(O, OctantEnvTruncation(D; flip = flip_operator(m))))
    lost = (; vbpeps = disc, octant = outside(P_octant), local_bp = outside(P_uniform))
    @info "cut_vbpeps $(m.name) β = $β with $(last(states)): weight outside the $D directions $lost"
    path = joinpath(VBPEPS_CHECK, m.name, "directions.csv")
    isfile(path) || write(path, "dims,dbeta,D_CE,beta,method,weight_outside\n")
    open(io -> foreach(k -> println(io, join((dims, m.dbeta, D, β, k, lost[k]), ",")), keys(lost)), path, "a")
    return Ocut
end

# The CE PEPOs of the model at betas with one of PEPO_METHODS. evolve_s and cut_s get the time of every β: the evolution from β = 0 (without making the layer of one time step) and the cut to D_CE;
# first_s: the part of evolve_s in the first evolution of bp_beta, which is the same for all β
function build_pepos(m; truncation = "local", betas = pepo_betas(m), layer = time_layers(m), evolve_s = Float64[], cut_s = Float64[], first_s = Float64[])
    timed(f, seconds) = (t0 = time(); O = f(); push!(seconds, time() - t0); O)
    truncation == "exact" && return Any[exact_pepo(m, β) for β in betas]
    truncation == "vbpeps" && return Any[cut_vbpeps(m, β; evolve_s, cut_s) for β in betas]
    layer(m.dbeta)
    truncation == "double" && return Any[timed(() -> double_pepo(m, β, layer, m.D_CE), evolve_s) for β in betas]
    base_method(truncation) in ("bp_t", "bp_beta") && return step_env_pepos(m, truncation, betas, layer; evolve_s, cut_s, first_s)
    alg = step_alg(m, truncation, m.D_CE)
    alg === nothing || return evolve_pepos(m, betas, layer, alg; seconds = evolve_s)
    return Any[timed(() -> cut_pepo(m, O, truncation, m.D_CE, layer(0.0)), cut_s) for O in evolve_pepos(m, betas, layer, NoEnvTruncation(truncrank(max(m.D_evolve, m.D_CE))); seconds = evolve_s)]
end

# The exact 3D PEPO of the classical Ising model at g = 0 (bond dimension 2): all terms commute, so e^{-βH} = Π_bonds e^{βJ sᵢsⱼ} exactly.
# We split every bond weight W[s, t] = e^{βJ s t} as W = Q·Qᵀ with Q = [√cosh(βJ) √sinh(βJ); √cosh(βJ) −√sinh(βJ)] (rows s = +1, −1) and put one Q on each of the six legs of a site:
#     O[p, p'; U, N, E, D, S, W] = δ_{p p'} Q[p, U] Q[p, N] Q[p, E] Q[p, D] Q[p, S] Q[p, W].
# The leg spaces are those of the CE PEPOs, so it replaces a CE PEPO of D_CE = 2 everywhere.
function exact_ising_pepo(β; J = 1.0)
    β * J >= 0 || error("exact_ising_pepo: only βJ ≥ 0 (ferromagnet; for βJ < 0, √sinh(βJ) is not real)")
    c, s = sqrt(cosh(β * J)), sqrt(sinh(β * J))
    Q = [c s; c -s]
    a = zeros(Float64, 2, 2, 2, 2, 2, 2, 2, 2)
    for p in 1:2, u in 1:2, n in 1:2, e in 1:2, d in 1:2, so in 1:2, w in 1:2
        a[p, p, u, n, e, d, so, w] = Q[p, u] * Q[p, n] * Q[p, e] * Q[p, d] * Q[p, so] * Q[p, w]
    end
    V = ComplexSpace(2)
    return TensorMap(a, (V ⊗ V') ← (V ⊗ V ⊗ V ⊗ V' ⊗ V' ⊗ V'))
end

# The exact PEPO of the classical Ising model on stacked triangular planes (bond dimension 2): a square lattice with an extra bond Jd between (x, y) and (x + 1, y + 1) in every plane.
# The legs E and S carry the spin p of the site itself, so W gives the spin a of the west neighbour and N the spin n of the north one. The bonds p-a, p-n and a-n then belong to this site:
#     O[p, p'; U, N, E, D, S, W] = δ_{p p'} Q[p, U] Q[p, D] δ_{E p} δ_{S p} e^{β(J p a + J p n + Jd a n)}   with n = N and a = W, and Q as in exact_ising_pepo.
# O is symmetric under UP <-> DOWN, but not under the reflections and the rotation of the square layer.
function exact_triangular_pepo(β; J = 1.0, Jd = 1.0)
    β * J >= 0 || error("exact_triangular_pepo: only βJ ≥ 0")
    c, s = sqrt(cosh(β * J)), sqrt(sinh(β * J))
    Q, spin = [c s; c -s], (1, -1)
    o = zeros(Float64, 2, 2, 2, 2, 2, 2, 2, 2)
    for p in 1:2, u in 1:2, d in 1:2, n in 1:2, a in 1:2
        o[p, p, u, n, p, d, p, a] = Q[p, u] * Q[p, d] * exp(β * (J * spin[p] * spin[a] + J * spin[p] * spin[n] + Jd * spin[a] * spin[n]))
    end
    V = ComplexSpace(2)
    return TensorMap(o, (V ⊗ V') ← (V ⊗ V ⊗ V ⊗ V' ⊗ V' ⊗ V'))
end
exact_pepo(m, β) = is_triangular(m) ? exact_triangular_pepo(β; m.J, m.Jd) : exact_ising_pepo(β; m.J)

# The real part of a complex cube-symmetric PEPO of a real Hamiltonian: with real observables its traces are the real parts of those of the PEPO, if the traced O is real. That holds for D_CE = 3
# (the legs 1, x and p), up to the truncation; the next legs carry products such as xp - px, and then the traced O is complex although the whole network is real.
const IMAG_TOL = 1.0e-3
traced_imag(PEPO) = (x = convert(Array, PEPO); o = sum(x[i, i, :, :, :, :, :, :] for i in axes(x, 1)); norm(imag(o)) / norm(o))
has_real_trace(PEPO) = scalartype(PEPO) <: Real || traced_imag(PEPO) < IMAG_TOL
function real_part_pepo(PEPO)
    scalartype(PEPO) <: Real && return PEPO
    has_real_trace(PEPO) || error("the traced O has an imaginary part of $(traced_imag(PEPO)) (relative): this D_CE or truncation method cannot be used with real numbers, choose another one")
    return TensorMap(real(convert(Array, PEPO)), space(PEPO))
end

# H is real, so ρ is equal to its transpose. On a leg of a complex PEPO that is a sign: -1 for a direction as p = i(b - b†), which changes sign under the transpose, and 1 for the others.
# The cuts keep this only approximately, and then O has small elements with an odd number of legs p. The order parameter can turn freely into that direction, but with an imaginary angle, so
# BP and CTMRG3D drift away instead of converging. Here we make the symmetry exact.
function transpose_symmetric_pepo(PEPO)
    scalartype(PEPO) <: Real && return PEPO
    x = convert(Array, PEPO)
    y, D = permutedims(x, (2, 1, 3, 4, 5, 6, 7, 8)), size(x, 3)
    turned(signs) = y .* [prod(signs[i[k]] for k in 3:8) for i in CartesianIndices(y)]
    signs = [real(dot(x[:, :, j, 1, 1, 1, 1, 1], y[:, :, j, 1, 1, 1, 1, 1])) < 0 ? -1.0 : 1.0 for j in 1:D]
    # a direction without elements where it is alone: the sign that fits best
    for j in 2:D
        other = [i == j ? -s : s for (i, s) in enumerate(signs)]
        norm(turned(other) - x) < norm(turned(signs) - x) && (signs = other)
    end
    z = turned(signs)
    norm(z - x) < 0.2 * norm(x) || @warn "transpose_symmetric_pepo: the PEPO differs from its transpose by $(norm(z - x) / norm(x))"
    return TensorMap((x + z) / 2, space(PEPO))
end

# The same PEPO in real numbers, without cube symmetry: x[..., a, ...] on U, N, E times conj(φ_a) and on D, S, W times φ_a with φ_a = 1 (real legs) or i (imaginary legs).
# A Gram matrix of a leg is real between two legs of the same kind and imaginary between different ones, so the eigenvectors V of its real part are legs of one kind. We also use the Gram matrix
# with the transposed tensor, because x and p = i(b - b†) can have the same weight. Then an element with an even number of imaginary legs is real and one with an odd number imaginary,
# and we take the kinds that fit best. nothing: there is no such basis (up to tol)
function nosym_pepo(PEPO; tol = 1.0e-5)
    scalartype(PEPO) <: Real && return PEPO
    x = convert(Array, PEPO)
    D = size(x, 3)
    unfold(p, q) = reshape(permutedims(x, (3, p, q, 4, 5, 6, 7, 8)), D, :)
    X, Xt = unfold(1, 2), unfold(2, 1)
    G = real(X * X')
    V = eigen(Symmetric(G + 0.3 * real(X * Xt'))).vectors
    # the legs with the largest weight first: the first one stays the leading one (init = :first)
    V = V[:, sortperm([dot(v, G, v) for v in eachcol(V)]; rev = true)]
    leg(y, G, k) = (perm = (k, (i for i in 1:8 if i != k)...); z = transpose(G) * reshape(permutedims(y, perm), size(y, k), :);
                    permutedims(reshape(z, size(y)[collect(perm)]), invperm(perm)))
    for k in 3:8
        x = leg(x, V, k)
    end
    wrong_part(kinds) = sum(i -> abs2(iseven(sum(kinds[i[k]] for k in 3:8)) ? imag(x[i]) : real(x[i])), CartesianIndices(x))
    kinds = argmin(wrong_part, [[0; digits(n; base = 2, pad = D - 1)] for n in 0:(2^(D - 1) - 1)])      # 1: imaginary
    φ = [kind == 1 ? 1.0im : 1.0 + 0.0im for kind in kinds]
    for k in 3:8
        x = leg(x, Diagonal(k <= 5 ? conj.(φ) : φ), k)
    end
    norm(imag(x)) < tol * norm(x) && return TensorMap(real(x), space(PEPO))
    @warn "nosym_pepo: no real gauge, imaginary part $(norm(imag(x)) / norm(x))"
    return nothing
end

# A tensor without symmetry as plain data, and back
pack_tensor(t) = (; cod = [(dim(v), isdual(v)) for v in codomain(t)], dom = [(dim(v), isdual(v)) for v in domain(t)], data = convert(Array, t))
_pf_space(v) = v[2] ? ComplexSpace(v[1])' : ComplexSpace(v[1])
_pf_prodspace(vs) = isempty(vs) ? one(ComplexSpace) : ⊗(map(_pf_space, vs)...)
unpack_tensor(p) = TensorMap(p.data, _pf_prodspace(p.cod) ← _pf_prodspace(p.dom))

# ======================================================================================================================
# Reading the PEPO files
# ======================================================================================================================
function read_pepo_file(name)
    path = pepo_file(name)
    isfile(path) || error("no PEPO file $path: run development/initial_pepos/make_pepos.jl first with CE_MODELS = $name" * (isempty(PEPO_TRUNCATION) ? "" : ", CE_PEPO_TRUNCATION = $PEPO_TRUNCATION"))
    return JLD2.load(path)
end
function pepo_index(f, β)
    i = findfirst(b -> isapprox(b, β; atol = 1.0e-10), f["beta"])
    i === nothing && error("β = $β is not in the PEPO file of $(f["model"]) (β = $(f["beta"])): run make_pepos.jl again with CE_MODELS = $(f["model"]), CE_PEPO_BETAS = $β")
    return i
end

# The 3D PEPOs of the model at betas (as TensorMaps, in the ClusterExpansions environment); an exact PEPO needs no file.
# version, only for bh_a and xy_h1.5: :real (the real part, cube symmetric), :nosym (real, without cube symmetry), :complex (cube symmetric) or :cube (the real part, or the complex PEPO if the traced O is complex)
function load_pepos(name, betas; version = :real)
    m = model_settings(name)
    m.exact && return [exact_pepo(m, β) for β in betas]
    f = read_pepo_file(name)
    version === :cube && (version = haskey(f, "pepo3d") ? :real : :complex)
    key = version === :real ? "pepo3d" : "pepo3d_$version"
    haskey(f, key) || error("$(pepo_file(name)) has no $key")
    return [unpack_tensor(f[key][pepo_index(f, β)]) for β in betas]
end

# The 2D tensors of the vbPEPS at betas, packed: O and M = [M1, M2] (the two observables). starts = true: also the start states of this χpeps after START_STEPS power steps
function load_bpeps_tensors(name, betas; chipeps = 0, starts = false)
    f = read_pepo_file(name)
    haskey(f, "O") || error("$(pepo_file(name)) has no 2D tensors for the vbPEPS: its traced O is complex")
    is = [pepo_index(f, β) for β in betas]
    init = model_init(model_settings(name))
    starts || return [(; O = f["O"][i], M = f["M"][i], init) for i in is]
    k = haskey(f, "chipeps") ? findfirst(==(chipeps), f["chipeps"]) : nothing
    k === nothing && error("the PEPO file of $name has no start states with χpeps = $chipeps: add it to START_CHIPEPS of pepos.jl and make the file again")
    return [(; O = f["O"][i], M = f["M"][i], init, start_steps = f["start_steps"], starts = [f["psi_start"][j][k][i] for j in eachindex(f["start_steps"])]) for i in is]
end

# ======================================================================================================================
# Start states of the vbPEPS
# ======================================================================================================================
# The BP start of the vbPEPS (start :bp): O with its UP leg closed by the BP message, so the boundary PEPS after one layer; the same tensor as the face of the BP start of CTMRG3D.
# χpeps > D_CE: the new directions of the virtual legs get Gaussian noise of relative size BP_START_NOISE (with too little noise the optimization can stop at
# the best state with bond D_CE, because the gradient in the new directions is almost zero); χpeps < D_CE: we keep the χpeps largest directions of every bond.
const BP_START_NOISE = 0.1
const BP_START_SEED = 1
const BP_MAXITER = 10_000
const BP_TOL = 1.0e-12

# BP on the plain array o[U, N, E, D, S, W] (bosonic, no symmetry sectors), as bp_fixed_point of src/ctmrg3D/belief_propagation3D.jl:
# random start (seed 1) or the first basis vector (init = :first, see model_init), every message normalised and with the sign (phase) of the previous one. Returns the six messages.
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

# input: a row of load_bpeps_tensors; O is packed with the legs (DOWN, UP; N, E, S, W). Returns the packed start state with bond dimension χ;
# seed: of the noise; message: another vector instead of the BP message
function bp_start_state(input, χ; seed = BP_START_SEED, message = nothing)
    o = permutedims(input.O.data, (2, 3, 4, 1, 5, 6))          # [U, N, E, D, S, W]
    μ = message === nothing ? bp_messages(o; input.init)[1] : message
    # DOWN is the leg to the next layer: [D, N, E, S, W]
    ψ = dropdims(sum(reshape(μ, :, 1, 1, 1, 1, 1) .* o; dims = 1); dims = 1)
    ψ = permutedims(ψ, (3, 1, 2, 4, 5))
    ψ = cut_start_bond(cut_start_bond(ψ, 1, χ), 2, χ)
    cod, dom = input.O.cod[1:1], [(χ, false), (χ, false), (χ, true), (χ, true)]
    arr = BP_START_NOISE * maximum(abs, ψ) .* randn(Random.Xoshiro(seed), eltype(ψ), (cod[1][1], χ, χ, χ, χ))
    arr[map(n -> 1:n, size(ψ))...] = ψ                         # noise only in the directions that ψ does not fill
    return (; cod, dom, data = arr / norm(arr))
end

# The start state of input after s power steps, or the BP start (s = :bp)
function start_state(input, s, χ)
    s === :bp && return bp_start_state(input, χ)
    j = findfirst(==(s), input.start_steps)
    j === nothing && error("the PEPO file has no vbPEPS start state after $s power steps (only $(input.start_steps))")
    return input.starts[j]
end

# The seed of the random start state at β, and the packed start states of the 2D tensor O for every χ of chipeps: starts[j][k] has START_STEPS[j] steps and bond dimension chipeps[k]
psi0_seed(β, dbeta) = PSI0_SEED_BASE + round(Int, β / dbeta)
bpeps_start_states(O, chipeps, seed) =
    [[(Random.seed!(seed); pack_tensor(ClusterExpansions.bpeps_initial_state(O, InfinitePEPO(O), ℂ^χ; maxiter_init = s)[1, 1])) for χ in chipeps] for s in START_STEPS]
