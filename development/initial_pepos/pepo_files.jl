# The PEPOs of the Ising compare runs and their files: the CE PEPOs are evolved once to all β (build_pepos, called by ising_model_3D_CE_pepos.jl) and saved, and every measurement reads them.
# Every tensor is stored as plain data (pack_tensor), because the BetterPEPSKit environment has another TensorKit version than ClusterExpansions.

const PEPO_DATA_DIR = normpath(joinpath(@__DIR__, "..", "..", "data", "pepos"))     # <repo>/data/pepos
const PSI0_SEED_BASE = 2000

# The file of these settings (kind = :ce, the CE PEPOs) or of the exact PEPOs (kind = :exact; D_CE and Δβ do not enter the name)
function pepo_file(D_CE, Δβ, J, g; kind = :ce)
    kind === :exact && return joinpath(PEPO_DATA_DIR, "ising_3D_exact_J$(Float64(J))_g$(Float64(g))_D2.jld2")
    kind === :ce || error("pepo_file: kind = :$kind, use :ce or :exact")
    return joinpath(PEPO_DATA_DIR, "ising_3D_J$(Float64(J))_g$(Float64(g))_D$(D_CE)_dbeta$(Float64(Δβ)).jld2")
end

# The seed of the start state of the vbPEPS at β (the same for every profile, so the same β always gets the same start state)
psi0_seed(β, Δβ) = PSI0_SEED_BASE + round(Int, β / Δβ)

# The vbPEPS start states in the PEPO files: the random tensor of the seed after START_STEPS[j] power-method steps (0 = the random tensor itself).
# Many power steps give an almost Z2-symmetric start (a saddle point of the cost); we start from 0 steps and use 1 step as the second start.
# 20 steps is the start of the old vbPEPS method (the k20 cases).
const START_STEPS = [0, 1, 20]

# The packed start states of the 2D tensor O at β for every χ of chipeps: starts[j][k] has START_STEPS[j] steps and bond dimension chipeps[k]
# (in the ClusterExpansions environment)
function bpeps_start_states(O, chipeps, seed)
    return [[(Random.seed!(seed); pack_tensor(ClusterExpansions.bpeps_initial_state(O, InfinitePEPO(O), ℂ^χ; maxiter_init = s)[1, 1])) for χ in chipeps]
            for s in START_STEPS]
end

# An error if the file f (at path) has no start states after 0 and 1 power steps (the starts of vbpeps_starts; an older file)
check_start_steps(f, path) = issubset([0, 1], get(f, "start_steps", Int[])) ||
    error("the vbPEPS start states of $path are not those of START_STEPS = $START_STEPS (an older file): make the PEPO file again")

# The BP start of the vbPEPS (start :bp): O with its UP leg closed by the BP message, so the boundary PEPS after one layer; the same tensor as the face of the BP start of CTMRG3D.
# χpeps > D_CE: the new directions of the virtual legs get Gaussian noise of relative size BP_START_NOISE (with too little noise the optimization can stop at
# the best state with bond D_CE, because the gradient in the new directions is almost zero); χpeps < D_CE: we keep the χpeps largest directions of every bond.
# We make it from O when we need it, so the PEPO files stay the same.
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

# input: a row of load_bpeps_tensors / load_model_bpeps_tensors; O is packed with the legs (DOWN, UP; N, E, S, W)
function bp_start_state(input)
    o = permutedims(input.O.data, (2, 3, 4, 1, 5, 6))          # [U, N, E, D, S, W]
    μ = bp_messages(o)[1]
    # DOWN is the leg to the next layer: [D, N, E, S, W]
    ψ = dropdims(sum(reshape(μ, :, 1, 1, 1, 1, 1) .* o; dims = 1); dims = 1)
    ψ = permutedims(ψ, (3, 1, 2, 4, 5))
    ref = input.starts[1]
    χ = size(ref.data, 2)
    ψ = cut_start_bond(cut_start_bond(ψ, 1, χ), 2, χ)
    arr = BP_START_NOISE * maximum(abs, ψ) .* randn(Random.Xoshiro(BP_START_SEED), eltype(ψ), size(ref.data))
    arr[map(n -> 1:n, size(ψ))...] = ψ                         # noise only in the directions that ψ does not fill
    return (; cod = ref.cod, dom = ref.dom, data = arr / norm(arr))
end

# The start state of input (a row of load_bpeps_tensors) after s power steps, or the BP start (s = :bp); an error if its PEPO file does not have it
function start_state(input, s)
    s === :bp && return bp_start_state(input)
    j = findfirst(==(s), input.start_steps)
    j === nothing && error("the PEPO file has no vbPEPS start state after $s power steps (only $(input.start_steps)): make it again with START_STEPS = $START_STEPS")
    return input.starts[j]
end

# A tensor without symmetry as plain data, and back
pack_tensor(t) = (; cod = [(dim(v), isdual(v)) for v in codomain(t)], dom = [(dim(v), isdual(v)) for v in domain(t)], data = convert(Array, t))
_pf_space(v) = v[2] ? ComplexSpace(v[1])' : ComplexSpace(v[1])
_pf_prodspace(vs) = isempty(vs) ? one(ComplexSpace) : ⊗(map(_pf_space, vs)...)
unpack_tensor(p) = TensorMap(p.data, _pf_prodspace(p.cod) ← _pf_prodspace(p.dom))

# The content of the file of these settings (a Dict); an error that says how to make it if it is not there
function read_pepo_file(D_CE, Δβ, J, g; kind = :ce)
    kind === :exact && D_CE != 2 && error("the exact PEPOs have bond dimension 2: choose dims with D_CE = 2, not $D_CE")
    path = pepo_file(D_CE, Δβ, J, g; kind)
    isfile(path) || error("No PEPO file $path: run development/initial_pepos/ising_model_3D_CE_pepos.jl first (in the ClusterExpansions environment), " *
                          "with D_CE = $D_CE, Δβ = $Δβ, J = $J, g = $g in its settings" * (kind === :exact ? " and EXACT_FILE = true" : ""))
    return JLD2.load(path)
end

# The index of β in the file (error if it is not there)
function pepo_index(f, β)
    i = findfirst(b -> isapprox(b, β; atol = 1.0e-10), f["beta"])
    i === nothing && error("β = $β is not in the PEPO file (D_CE = $(f["D_CE"]), β = $(f["beta"])): add it to BETAS of development/initial_pepos/ising_model_3D_CE_pepos.jl and run it again")
    return i
end

# The 3D PEPOs at the β of β_obs (as TensorMaps; in the ClusterExpansions environment)
function load_pepos(β_obs, Δβ, D_CE, J, g; kind = :ce)
    f = read_pepo_file(D_CE, Δβ, J, g; kind)
    return [unpack_tensor(f["pepo3d"][pepo_index(f, β)]) for β in β_obs]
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

# ======================================================================================================================
# CE: the PEPOs for all β, built once
# ======================================================================================================================
# The PEPOs at all β of the list β_obs (increasing, multiples of Δβ_iter)
function build_pepos(β_obs, Δβ_iter, D, J, g)
    @assert issorted(β_obs) "β_obs must be increasing"
    trunc_alg = NoEnvTruncation(truncrank(D))
    ce_alg = ising_operators(J, g, 0.0; T = BigFloat, symmetry = nothing)
    ΔO = ClusterExpansions.evolution_operator_cubic(ce_alg, Δβ_iter; T_conv = Float64)
    O = ClusterExpansions.evolution_operator_cubic(ce_alg, 0.0; T_conv = Float64)
    Os = Any[]
    β_now = 0.0
    for β in β_obs
        # number of time steps from the previous β to this one
        nsteps = round(Int, (β - β_now) / Δβ_iter)
        @assert abs(nsteps - (β - β_now) / Δβ_iter) < 1.0e-8 "β = $β is not a multiple of Δβ_iter = $Δβ_iter"
        for _ in 1:nsteps
            # rot_invariance = true: one Takagi projector pair for all six legs, so every O is exactly symmetric under the cube rotations and reflections (needed by the C4v CTMRG of vbPEPS)
            O, = approximate_state((O, ΔO), trunc_alg; rot_invariance = true)
        end
        β_now = β
        push!(Os, deepcopy(O))   # copy, so that later steps cannot change an earlier O
    end
    return Os
end

# The 2D tensors of the vbPEPS at the β of β_obs, packed: [(; O, M, starts, start_steps)] with starts[j] the start state of this chipeps after start_steps[j]
# power steps (the start_steps of the file)
function load_bpeps_tensors(β_obs, Δβ, D_CE, J, g, chipeps; kind = :ce)
    f = read_pepo_file(D_CE, Δβ, J, g; kind)
    k = findfirst(==(chipeps), f["chipeps"])
    k === nothing && error("chipeps = $chipeps has no start states in the PEPO file (chipeps = $(f["chipeps"])): add it to CHIPEPS of development/initial_pepos/ising_model_3D_CE_pepos.jl and run it again")
    check_start_steps(f, pepo_file(D_CE, Δβ, J, g; kind))
    steps = f["start_steps"]
    return [(; O = f["O"][i], M = f["M"][i], starts = [f["psi_start"][j][k][i] for j in eachindex(steps)], start_steps = steps) for i in (pepo_index(f, β) for β in β_obs)]
end
