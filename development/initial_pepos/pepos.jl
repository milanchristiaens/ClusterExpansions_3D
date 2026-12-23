# The PEPOs of all models: how we make them, save them and read them, and the start of the vbPEPS from the BP messages. The models are in models.jl.
# Run as a script it makes the PEPO files of the models of CE_MODELS, data/pepos/<model>/D<D_CE>_<method>_dbeta<Δβ>.jld2, so that all algorithms contract exactly the same PEPOs.
# Every tensor is stored as plain data (pack_tensor), because the BetterPEPSKit environment has another TensorKit version than ClusterExpansions.

const MAKE_PEPOS = abspath(PROGRAM_FILE) == @__FILE__
if MAKE_PEPOS
    using TensorKit, TensorKitTensors, MPSKit, PEPSKit, ClusterExpansions
    using JLD2, LinearAlgebra, Random, TimerOutputs
    include(joinpath(@__DIR__, "models.jl"))
    include(joinpath(@__DIR__, "..", "tools", "run_tools.jl"))
    include(joinpath(@__DIR__, "..", "tools", "timing_io.jl"))
end

# ======================================================================================================================
# Settings (a Hortense job may pass CE_MODELS (names separated by +), CE_PEPO_TRUNCATION (models.jl) and CE_PEPO_BETAS (more β))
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

# Evolves O from β = 0 with the truncation alg; the PEPOs at all betas (increasing). The smaller last step of a β is not used for the next β.
function evolve_pepos(m, betas, layer, alg; dbeta = m.dbeta)
    step(O, dβ) = first(approximate_state((O, layer(dβ)), alg; rot_invariance = model_rot_invariance(m)))
    O, Os, n_now = layer(0.0), Any[], 0
    for β in betas
        n, rest = time_steps(β, dbeta)
        for _ in (n_now + 1):n
            O = step(O, dbeta)
        end
        n_now = n
        push!(Os, rest > 0 ? step(O, rest) : deepcopy(O))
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

# the truncation of one time step of the methods step and steptrace (nothing for the others)
step_alg(m, method, D) = method == "step" ? NoEnvTruncation(truncrank(D)) :
                         base_method(method) == "steptrace" ? BPEnvTruncation(D; Dmid = max(m.D_evolve, D), weight = trace_weight(method)) : nothing

# The single cut to D of the methods once and trace
function cut_pepo(m, O, method, D, one_layer)
    rot_invariance = model_rot_invariance(m)
    method == "once" && return first(approximate_state((O, one_layer), NoEnvTruncation(truncrank(D)); rot_invariance))
    base_method(method) == "trace" || error("unknown method $method: use one of $(join(PEPO_METHODS, ", "))")
    return first(truncate_bp(O, BPEnvTruncation(D; weight = trace_weight(method)); rot_invariance))
end

# The CE PEPOs of the model at betas with one of PEPO_METHODS
function build_pepos(m; truncation = "step", betas = pepo_betas(m))
    truncation == "exact" && return Any[exact_ising_pepo(β; J = m.J) for β in betas]
    layer = time_layers(m)
    truncation == "double" && return Any[double_pepo(m, β, layer, m.D_CE) for β in betas]
    alg = step_alg(m, truncation, m.D_CE)
    alg === nothing || return evolve_pepos(m, betas, layer, alg)
    return Any[cut_pepo(m, O, truncation, m.D_CE, layer(0.0)) for O in evolve_pepos(m, betas, layer, NoEnvTruncation(truncrank(max(m.D_evolve, m.D_CE))))]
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

# The real part of a complex cube-symmetric PEPO of a real Hamiltonian: with real observables its traces are the real parts of those of the PEPO, if the traced O is real. That holds for D_CE = 3
# (the legs 1, x and p), up to the truncation; the next legs carry products such as xp - px, and then the traced O is complex although the whole network is real.
const IMAG_TOL = 1.0e-3
traced_imag(PEPO) = (x = convert(Array, PEPO); o = sum(x[i, i, :, :, :, :, :, :] for i in axes(x, 1)); norm(imag(o)) / norm(o))
function real_part_pepo(PEPO)
    scalartype(PEPO) <: Real && return PEPO
    im_O = traced_imag(PEPO)
    im_O < IMAG_TOL || error("the traced O has an imaginary part of $im_O (relative): this D_CE or truncation method cannot be used with real numbers, choose another one")
    return TensorMap(real(convert(Array, PEPO)), space(PEPO))
end

# The same PEPO in real numbers, without cube symmetry: x[..., a, ...] on U, N, E times conj(φ_a) and on D, S, W times φ_a with φ_a = 1 (real legs) or i (imaginary legs).
# conj(x) = R·x on a leg gives R (eigenvalue 1: real, -1: imaginary) from the tensors with one leg excited.
function nosym_pepo(PEPO; tol = 1.0e-5)
    scalartype(PEPO) <: Real && return PEPO
    x = convert(Array, PEPO)
    A = reshape(permutedims(x[:, :, :, 1, 1, 1, 1, 1], (3, 1, 2)), size(x, 3), :)
    R = real(conj(A) * pinv(A))
    ev = eigen(Symmetric((R + R') / 2))
    # in both groups the legs with the largest weight first, and all of them ordered by weight: the first one stays the leading one (init = :first)
    G = Hermitian(A * A')
    legs = map((ev.vectors[:, ev.values .> 0], ev.vectors[:, ev.values .<= 0])) do W
        w = eigen(Hermitian(W' * G * W))
        (; w = w.values, V = W * w.vectors)
    end
    V, φ, w = [legs[1].V legs[2].V], [ones(ComplexF64, length(legs[1].w)); fill(1.0im, length(legs[2].w))], [legs[1].w; legs[2].w]
    order = sortperm(w; rev = true)
    V, φ = V[:, order], φ[order]
    leg(y, G, k) = (perm = (k, (i for i in 1:8 if i != k)...); z = transpose(G) * reshape(permutedims(y, perm), size(y, k), :);
                    permutedims(reshape(z, size(y)[collect(perm)]), invperm(perm)))
    for k in 3:8
        x = leg(x, V * Diagonal(k <= 5 ? conj.(φ) : φ), k)
    end
    norm(imag(x)) < tol * norm(x) || error("nosym_pepo: no real gauge, imaginary part $(norm(imag(x)) / norm(x))")
    return TensorMap(real(x), space(PEPO))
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
    isfile(path) || error("no PEPO file $path: run development/initial_pepos/pepos.jl first with CE_MODELS = $name" * (isempty(PEPO_TRUNCATION) ? "" : ", CE_PEPO_TRUNCATION = $PEPO_TRUNCATION"))
    return JLD2.load(path)
end
function pepo_index(f, β)
    i = findfirst(b -> isapprox(b, β; atol = 1.0e-10), f["beta"])
    i === nothing && error("β = $β is not in the PEPO file of $(f["model"]) (β = $(f["beta"])): run pepos.jl again with CE_MODELS = $(f["model"]), CE_PEPO_BETAS = $β")
    return i
end

# The 3D PEPOs of the model at betas (as TensorMaps, in the ClusterExpansions environment); an exact PEPO needs no file.
# nosym = true: the real ones without cube symmetry (only in the files of bh_a and xy_h1.5)
function load_pepos(name, betas; nosym = false)
    m = model_settings(name)
    m.exact && return [exact_ising_pepo(β; J = m.J) for β in betas]
    f, key = read_pepo_file(name), nosym ? "pepo3d_nosym" : "pepo3d"
    haskey(f, key) || error("$(pepo_file(name)) has no $key")
    return [unpack_tensor(f[key][pepo_index(f, β)]) for β in betas]
end

# The 2D tensors of the vbPEPS at betas, packed: O and M = [M1, M2] (the two observables). starts = true: also the start states of this χpeps after START_STEPS power steps
function load_bpeps_tensors(name, betas; chipeps = 0, starts = false)
    f = read_pepo_file(name)
    is = [pepo_index(f, β) for β in betas]
    starts || return [(; O = f["O"][i], M = f["M"][i]) for i in is]
    k = haskey(f, "chipeps") ? findfirst(==(chipeps), f["chipeps"]) : nothing
    k === nothing && error("the PEPO file of $name has no start states with χpeps = $chipeps: add it to START_CHIPEPS of pepos.jl and make the file again")
    return [(; O = f["O"][i], M = f["M"][i], start_steps = f["start_steps"], starts = [f["psi_start"][j][k][i] for j in eachindex(f["start_steps"])]) for i in is]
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
# random start (seed 1), every message normalised and with the sign (phase) of the previous one. Returns the six messages.
function bp_messages(o; maxiter = BP_MAXITER, tol = BP_TOL)
    opp = (4, 5, 6, 1, 2, 3)
    function contract_except(μs, f)
        others = Tuple(j for j in 1:6 if j != f)
        return reshape(permutedims(o, (f, others...)), size(o, f), :) * reduce(kron, (μs[j] for j in reverse(others)))
    end
    rng = Random.Xoshiro(1)
    μs = [(v = randn(rng, eltype(o), size(o, k)); v / norm(v)) for k in 1:6]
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

# input: a row of load_bpeps_tensors; O is packed with the legs (DOWN, UP; N, E, S, W). Returns the packed start state with bond dimension χ
function bp_start_state(input, χ)
    o = permutedims(input.O.data, (2, 3, 4, 1, 5, 6))          # [U, N, E, D, S, W]
    μ = bp_messages(o)[1]
    # DOWN is the leg to the next layer: [D, N, E, S, W]
    ψ = dropdims(sum(reshape(μ, :, 1, 1, 1, 1, 1) .* o; dims = 1); dims = 1)
    ψ = permutedims(ψ, (3, 1, 2, 4, 5))
    ψ = cut_start_bond(cut_start_bond(ψ, 1, χ), 2, χ)
    cod, dom = input.O.cod[1:1], [(χ, false), (χ, false), (χ, true), (χ, true)]
    arr = BP_START_NOISE * maximum(abs, ψ) .* randn(Random.Xoshiro(BP_START_SEED), eltype(ψ), (cod[1][1], χ, χ, χ, χ))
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

# ======================================================================================================================
# The PEPO files (only when this file runs as a script)
# ======================================================================================================================
# the largest relative change of O under the permutations of its six legs of the symmetry of the model (the cube, or a square layer and UP <-> DOWN)
function lattice_asymmetry(PEPO, m)
    x = convert(Array, PEPO)
    o = sum(x[p, p, :, :, :, :, :, :] for p in axes(x, 1))
    perms = [(1, 3, 2, 4, 6, 5), (4, 5, 6, 1, 2, 3), (4, 2, 3, 1, 5, 6), (1, 5, 3, 4, 2, 6)]
    is_layered(m) || append!(perms, [(2, 1, 3, 5, 4, 6), (3, 2, 1, 6, 5, 4)])
    return maximum(norm(permutedims(o, p) - o) / norm(o) for p in perms)
end

function make_pepo_file(name)
    m, path = model_settings(name), pepo_file(name)
    # the β of the model, those of CE_PEPO_BETAS and those already in the file
    betas = vcat(pepo_betas(m), env_override("CE_PEPO_BETAS", parse_betas, Float64[]), isfile(path) ? JLD2.load(path, "beta") : Float64[])
    betas = sort(unique(round.(betas; digits = 8)))
    reset_timer!(ClusterExpansions.to)
    t0 = time()
    Os = TimerOutputs.timeit(() -> build_pepos(m; truncation = pepo_truncation(m), betas), ClusterExpansions.to, "PEPOs of all β")
    asym = maximum(O -> lattice_asymmetry(O, m), Os)
    eltypes = unique(string(scalartype(O)) for O in Os)
    # a complex PEPO (bh_a, xy_h1.5): we save its real part (all we need for the traces) and the real PEPO without cube symmetry
    nosym = any(O -> scalartype(O) <: Complex, Os) ? (; pepo3d_nosym = [pack_tensor(nosym_pepo(O)) for O in Os]) : (;)
    Os = map(real_part_pepo, Os)
    O2 = map(ClusterExpansions.bpeps_pepo_tensor, Os)
    M2 = [[pack_tensor(ClusterExpansions.bpeps_pepo_tensor(O, obs)) for obs in model_observables(m)] for O in Os]
    data = (; model = m.name, beta = betas, D_CE = m.D_CE, dbeta = m.dbeta, pepo = pepo_name(m), pepo3d = map(pack_tensor, Os), nosym..., O = map(pack_tensor, O2), M = M2)
    chipeps = get(START_CHIPEPS, m.name, Int[])
    if !isempty(chipeps)
        starts = [bpeps_start_states(O, chipeps, psi0_seed(β, m.dbeta)) for (β, O) in zip(betas, O2)]
        psi_start = [[[starts[i][j][k] for i in eachindex(Os)] for k in eachindex(chipeps)] for j in eachindex(START_STEPS)]
        data = (; data..., psi_start, chipeps, start_steps = START_STEPS)
    end
    # first a temporary file and then a new name, so a job that reads the file never sees half of one
    mkpath(dirname(path))
    tmp = replace(path, r"\.jld2$" => "_tmp.jld2")
    jldsave(tmp; data...)
    mv(tmp, path; force = true)
    write_timer_csv(replace(path, r"\.jld2$" => "_timing.csv"), timer_rows(ClusterExpansions.to))
    @info "$name: $(length(Os)) PEPOs in $(round(time() - t0; digits = 1)) s, element type $(join(eltypes, ", ")), largest lattice asymmetry $asym, saved to $path"
    asym < 1.0e-10 || @warn "$name: O does not have the symmetry of its lattice ($asym)"
    return nothing
end

if MAKE_PEPOS
    foreach(make_pepo_file, split(get(ENV, "CE_MODELS", join(sort(collect(keys(MODELS))), "+")), '+'))
end
