# The models of the BP comparison (the transverse-field Ising model at g ≠ 0 and the Bose-Hubbard model) and their PEPO files.
# Every model has its cluster expansion, its two observables and its β list; the CE PEPOs are evolved once to all β (build_model_pepos) and saved
# by models_3D_CE_pepos.jl, and the compare runs read them (load_model_pepos).

const MODEL_PEPO_DIR = normpath(joinpath(@__DIR__, "..", "..", "data", "pepos"))

# kind :ising: H = -J Σ σᶻσᶻ - g J Σ σˣ (ising_operators); observables σᶻ and σˣ.
# With Jz the bonds along z have the coupling Jz instead of J (layers coupled along z): no cube symmetry, so every plane has its own 2D cluster expansion and the PEPO keeps the symmetry of a
# square layer (rot_invariance = :layer). CTMRG3D, CTMRG3DOctantGeneral, BP and vbPEPS (layer by layer along z) can use it, CTMRG3DOctant cannot.
# kind :bose_hubbard: H = -t Σ (b†b + h.c.) + U/2 Σ n(n-1) - μ Σ n + δ Σ (b† + b) with at most `cutoff` bosons per site (bose_hubbard_operators); observables n and
# (b + b†)/2 (ρ = ⟨n⟩, ρs = ⟨(b + b†)/2⟩², the field δ makes ⟨b⟩ real). The hopping b†b + bb† = (xx + pp)/2 with x = b + b† and p = i(b - b†), so in a cube-symmetric PEPO the x legs are real and
# the p legs imaginary (symmetry "Oh" with complex numbers). After the trace over the physical legs O is real again (terms with an odd number of p legs cancel), so at D_CE = 3 the
# contraction only needs the real part of the PEPO (real_part_pepo). A start from random tensors can order in any direction of the phase of b and then turns only slowly, so for these
# models BP starts from the first basis vector on every leg (model_init). The same PEPO in real numbers without cube symmetry is nosym_pepo: its legs carry b† and b themselves.
# kind :xy: hard-core bosons at half filling (μ = 0) written as spins: b† = S⁺, so H = -2t Σ (SˣSˣ + SʸSʸ) + 2δ Σ Sˣ; we rotate the axes (x, y, z) -> (z, x, y),
# which gives H = -2t Σ (SᶻSᶻ + SˣSˣ) + 2δ Σ Sᶻ (heisenberg_operators): real and cube symmetric. Observables Sᶻ = Re⟨b⟩ and Sˣ = -Im⟨b⟩ (ρs = ⟨Sᶻ⟩² + ⟨Sˣ⟩²; ρ = 1/2).
# kind :xxz: H = Jxy Σ (SˣSˣ + SʸSʸ) + Jz Σ SᶻSᶻ, antiferromagnetic, with a rotation by π around y on one sublattice: H = -Jxy Σ SˣSˣ + Jxy Σ SʸSʸ - Jz Σ SᶻSᶻ + 2δ Σ Sᶻ.
# Every bond term is then positive in real numbers (SʸSʸ = -(iSʸ)(iSʸ)), so O is real and cube symmetric, and ⟨Sᶻ⟩, ⟨Sˣ⟩ are the staggered magnetizations. D_CE = 4: 1 and the three spin operators.
# kind :xy_field: H = -J Σ (SˣSˣ + SʸSʸ) - h Σ Sᶻ + 2δ Σ Sˣ, hard-core bosons away from half filling: complex O as :bose_hubbard. Observables Sᶻ (magnetization along the field) and Sˣ (the order).
# beta_c: our estimate of the true βc (the warm rule starts cold near it, vbPEPS runs both starts close to it): for the Ising models the crossing of the Binder cumulant of tfim_3d_qmc.jl at L = 16, 24 and 32,
# for bh_b the QMC value Tc = 2.0169 t (Carrasquilla and Rigol, PRA 86, 043629 (2012)), for bh_a that value for the effective hard-core bosons between
# n = 1 and n = 2 (hopping 2t at μ = U, corrections of order t/U), for heis_af Tc = 0.946 J (Sandvik, PRL 80, 5196 (1998)), for xxz_d2 and xy_h1.5 the crossings of
# xxz_3d_qmc.jl at L = 6, 10 and 14; betas: the β of the observations (multiples of dbeta), from just below the BP βc to above beta_c;
# betas_high: two β deep in the ordered phase (about 1.5 and 2 times beta_c), to see whether BP and the other methods meet again at low temperature;
# betas_octvb (optional): the β of the octant and vbPEPS cases instead of betas, more β where those methods start to order;
# vbpeps: we also save the 2D tensors and start states of the vbPEPS;
# D_CE, D_evolve: cuts between two groups of equal singular values of the bond (a cut inside a group breaks the symmetry of the model): 1 + 2 + 2 + 3 + 2 for bh_a, bh_b and xy_h1.5,
# 1 + 3 + 3 + 3 for heis_af, 1 + 1 + 2 + 1 + 2 + 1 + 2 for xxz_d2; for the Ising models the fourth and fifth value are nearly equal. bh_a and xy_h1.5: D_CE = 3, only there the traced O is real
# ising_g0: the classical Ising model with its exact PEPO (D = 2, no time steps, so any β)
const MODELS = Dict(
    "ising_g0"  => (; kind = :ising, exact = true, J = 1.0, g = 0.0, D_CE = 2, dbeta = 0.0025, beta_c = 0.2216546, vbpeps = true,
                    betas = [0.21, 0.22, 0.221, 0.2217, 0.2222, 0.2225, 0.2235, 0.225, 0.23, 0.25], betas_high = [0.30, 0.35]),
    "tfim_g2"   => (; kind = :ising, J = 1.0, g = 2.0, D_CE = 5, D_evolve = 6, dbeta = 0.005, beta_c = 0.2385, vbpeps = true,
                    betas = [0.205, 0.21, 0.215, 0.22, 0.225, 0.23, 0.235, 0.24, 0.25, 0.27], betas_high = [0.35, 0.45],
                    betas_octvb = [0.205, 0.215, 0.225, 0.23, 0.235, 0.24, 0.245, 0.25, 0.26, 0.27]),
    "tfim_g3.5" => (; kind = :ising, J = 1.0, g = 3.5, D_CE = 5, D_evolve = 6, dbeta = 0.005, beta_c = 0.2826, vbpeps = true,
                    betas = [0.24, 0.25, 0.26, 0.27, 0.275, 0.28, 0.285, 0.29, 0.30, 0.33], betas_high = [0.42, 0.55]),
    "tfim_g4.5" => (; kind = :ising, J = 1.0, g = 4.5, D_CE = 5, D_evolve = 6, dbeta = 0.005, beta_c = 0.3845, vbpeps = true,
                    betas = [0.30, 0.31, 0.32, 0.34, 0.36, 0.37, 0.38, 0.39, 0.41, 0.45], betas_high = [0.55, 0.75]),
    "tfim_layer" => (; kind = :ising, J = 1.0, Jz = 0.5, g = 3.5, D_CE = 5, D_evolve = 6, dbeta = 0.005, beta_c = 0.42, vbpeps = true,
                    betas = [0.35, 0.36, 0.37, 0.38, 0.39, 0.40, 0.41, 0.42, 0.43, 0.45], betas_high = [0.60, 0.80]),
    "bh_a"      => (; kind = :bose_hubbard, t = 1.0, U = 40.0, V = 0.0, μ = 40.0, δ = 0.002, cutoff = 2, D_CE = 3, D_evolve = 5, dbeta = 0.005, beta_c = 0.248, vbpeps = true,
                    betas = [0.19, 0.195, 0.20, 0.21, 0.22, 0.23, 0.24, 0.25, 0.26, 0.30], betas_high = [0.40, 0.50]),
    "bh_b"      => (; kind = :xy, t = 1.0, δ = 0.002, D_CE = 3, D_evolve = 10, dbeta = 0.005, beta_c = 0.496, vbpeps = true,
                    betas = [0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48, 0.49, 0.50, 0.53], betas_high = [0.70, 0.90],
                    betas_octvb = [0.42, 0.44, 0.45, 0.46, 0.47, 0.48, 0.49, 0.50, 0.515, 0.525, 0.53]),
    "heis_af"   => (; kind = :xxz, Jxy = 1.0, Jz = 1.0, δ = 0.002, D_CE = 4, D_evolve = 10, dbeta = 0.01, beta_c = 1.057, vbpeps = true,
                    betas = [0.86, 0.90, 0.94, 0.98, 1.01, 1.04, 1.07, 1.10, 1.15, 1.25], betas_high = [1.5, 2.0]),
    "xxz_d2"    => (; kind = :xxz, Jxy = 1.0, Jz = 2.0, δ = 0.0, D_CE = 4, D_evolve = 10, dbeta = 0.01, beta_c = 0.454, vbpeps = true,
                    betas = [0.40, 0.41, 0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.49, 0.52], betas_high = [0.70, 0.90]),
    "xy_h1.5"   => (; kind = :xy_field, J = 1.0, h = 1.5, δ = 0.002, D_CE = 3, D_evolve = 8, dbeta = 0.01, beta_c = 1.148, vbpeps = true,
                    betas = [0.95, 1.0, 1.05, 1.08, 1.10, 1.12, 1.15, 1.2, 1.25, 1.35], betas_high = [1.7, 2.2]),
)

# The PEPO of the long runs for a model at a given D_CE, chosen from the figures of plot_pepo_methods.jl: the truncation method (PEPO_METHODS below, trace with its weight) and Δβ.
# A model and D_CE that are not in the table use the method "once" and the dbeta of the model.
const PEPO_CHOICE = Dict{Tuple{String, Int}, @NamedTuple{method::String, dbeta::Float64}}(
    # ("tfim_g4.5", 3) => (; method = "trace_w0.1", dbeta = 0.005),
)

# <model>_D<D>: the same model with another D_CE, for example tfim_g4.5_D5
function model_settings(name)
    k = match(r"^(.*)_D(\d+)$", name)
    base, m = haskey(MODELS, name) ? (name, MODELS[name]) :
              k !== nothing && haskey(MODELS, k[1]) ? (String(k[1]), (; MODELS[k[1]]..., D_CE = parse(Int, k[2]))) :
              error("unknown model $name: the models are $(sort(collect(keys(MODELS)))), with _D<D_CE> behind the name for another D_CE")
    return (; method = "once", m..., get(PEPO_CHOICE, (base, m.D_CE), (;))...)
end

is_layered(m) = m.kind === :ising && haskey(m, :Jz)
model_rot_invariance(m) = is_layered(m) ? :layer : true
# every cube-symmetric model uses the symmetry "Oh" in the cluster expansion (all six legs equal); a layered model has one expansion per plane, without it

function model_ce(m)
    is_layered(m) && return ising_operators((m.J, m.J, m.Jz), m.g * m.J)
    m.kind === :ising && return ising_operators(m.J, m.g, 0.0; T = BigFloat, symmetry = "Oh")
    m.kind === :bose_hubbard && return bose_hubbard_operators(m.t, m.U, m.V, m.μ; δ = m.δ, cutoff = m.cutoff, T = Complex{BigFloat}, symmetry = "Oh")
    m.kind === :xxz && return heisenberg_operators(-m.Jxy, m.Jxy, -m.Jz, 2 * m.δ; T = BigFloat, symmetry = "Oh")
    if m.kind === :xy_field
        ce = heisenberg_operators(-m.J, -m.J, 0.0, -m.h; T = Complex{BigFloat}, symmetry = "Oh")
        onesite = ce.onesite_op + 2 * m.δ * SpinOperators.S_x(Complex{BigFloat}, Trivial)
        return ClusterExpansion(ce.twosite_op, onesite; ce.T, ce.spaces, ce.symmetry, ce.envspace)
    end
    m.kind === :xy && return heisenberg_operators(-2 * m.t, 0.0, -2 * m.t, 2 * m.δ; T = BigFloat, symmetry = "Oh")
    error("unknown model kind $(m.kind)")
end

model_observables(m) = m.kind === :ising ? [SpinOperators.σᶻ(Float64, Trivial), SpinOperators.σˣ(Float64, Trivial)] :
                       m.kind in (:xy, :xxz, :xy_field) ? [SpinOperators.S_z(Float64, Trivial), SpinOperators.S_x(Float64, Trivial)] :
                       [BosonOperators.n(Float64, Trivial; cutoff = m.cutoff),
                        (BosonOperators.b⁻(Float64, Trivial; cutoff = m.cutoff) + BosonOperators.b⁺(Float64, Trivial; cutoff = m.cutoff)) / 2]
model_observable_names(m) = m.kind === :ising ? ("sz", "sx") : m.kind in (:xy, :xxz, :xy_field) ? ("Sz", "Sx") : ("n", "b")

# The ways to get ρ(β) with bond dimension D_CE. All but the first start from the evolution at the larger D_evolve with the local truncation (NoEnvTruncation) or from products of PEPOs.
#   step:       local truncation to D_CE at every time step
#   once:       evolution at D_evolve, one local truncation to D_CE at every β that we save
#   trace:      as once, but the cut uses the BP environment of Tr(O) (truncate_bp), the network of the observables
#   steptrace:  the cut of trace at every time step (local truncation to D_evolve first)
#   double:     ρ(Δβ) squared up to β, with a local truncation to D_CE after every product
# trace and steptrace may have the weight of the response E behind their name, for example trace_w0.03 (otherwise TRACE_WEIGHT)
const PEPO_METHODS = ("step", "once", "trace", "steptrace", "double")
const TRACE_WEIGHT = 0.1
base_method(method) = replace(method, r"^(trace|steptrace)_w[0-9.]+$" => s"\1")
trace_weight(method) = (w = match(r"_w([0-9.]+)$", method); w === nothing ? TRACE_WEIGHT : parse(Float64, w[1]))
# CE_PEPO_TRUNCATION: one method for all models instead of PEPO_CHOICE
const PEPO_TRUNCATION = get(ENV, "CE_PEPO_TRUNCATION", "")
base_method(PEPO_TRUNCATION) in ("", PEPO_METHODS...) || error("CE_PEPO_TRUNCATION = $PEPO_TRUNCATION: use one of $(join(PEPO_METHODS, ", "))")

pepo_truncation(m) = get(m, :exact, false) ? "exact" : isempty(PEPO_TRUNCATION) ? m.method : PEPO_TRUNCATION
# the end of the file and row names: nothing for step and the exact PEPO
method_suffix(t) = t in ("step", "exact") ? "" : "_$t"

function model_pepo_file(name; truncation = pepo_truncation(model_settings(name)))
    m, base = model_settings(name), replace(name, r"_D\d+$" => "")
    return joinpath(MODEL_PEPO_DIR, "model_3D_$(base)_D$(m.D_CE)_dbeta$(m.dbeta)$(method_suffix(truncation)).jld2")
end

# The model name in the results file ends like the PEPO file, so that the rows of different PEPOs are not mixed; D_CE has its own column
model_row_name(name) = replace(name, r"_D\d+$" => "") * method_suffix(pepo_truncation(model_settings(name)))

# the start of the BP messages: the first basis vector for the models with a complex PEPO
model_init(m) = m.kind in (:bose_hubbard, :xy_field) ? :first : :random

# all β of the PEPO file: the observations and the high β
pepo_betas(m) = sort(unique(vcat(m.betas, get(m, :betas_octvb, Float64[]), m.betas_high)))

# The β of a compare job: "high" the betas_high, "octvb" the β of the octant and vbPEPS cases and the betas_high, otherwise a list separated by _
function job_betas(m, s)
    s == "high" && return m.betas_high
    s == "octvb" && return sort(vcat(get(m, :betas_octvb, m.betas), m.betas_high))
    return parse_betas(s)
end

# Evolves O from β = 0 with ΔO = ρ(dbeta) and the truncation alg; the PEPOs at all betas
function evolve_pepos(m, betas, ΔO, one_layer, alg; dbeta = m.dbeta)
    O, Os, β_now = one_layer, Any[], 0.0
    for β in betas
        nsteps = round(Int, (β - β_now) / dbeta)
        @assert abs(nsteps - (β - β_now) / dbeta) < 1.0e-8 "β = $β is not a multiple of dbeta = $dbeta"
        for _ in 1:nsteps
            O, = approximate_state((O, ΔO), alg; rot_invariance = model_rot_invariance(m))
        end
        β_now = β
        push!(Os, deepcopy(O))
    end
    return Os
end

# ρ(β) from ΔO = ρ(dbeta) by squaring (binary expansion of β / dbeta), truncated to D after every product
function double_pepo(m, β, ΔO, D; dbeta = m.dbeta)
    n, A, R = round(Int, β / dbeta), ΔO, nothing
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

model_scalar(ce_alg) = ce_alg.T <: Complex ? ComplexF64 : Float64

# The CE PEPOs of the model at all β of pepo_betas with one of PEPO_METHODS
function build_model_pepos(m; truncation = "step")
    betas = pepo_betas(m)
    get(m, :exact, false) && return Any[exact_ising_pepo(β; J = m.J) for β in betas]
    ce_alg = model_ce(m)
    ΔO, one_layer = (ClusterExpansions.evolution_operator_cubic(ce_alg, dβ; T_conv = model_scalar(ce_alg)) for dβ in (m.dbeta, 0.0))
    truncation == "double" && return Any[double_pepo(m, β, ΔO, m.D_CE) for β in betas]
    alg = step_alg(m, truncation, m.D_CE)
    alg === nothing || return evolve_pepos(m, betas, ΔO, one_layer, alg)
    return Any[cut_pepo(m, O, truncation, m.D_CE, one_layer) for O in evolve_pepos(m, betas, ΔO, one_layer, NoEnvTruncation(truncrank(max(m.D_evolve, m.D_CE))))]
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

# The PEPOs of the model at the β of β_obs (as TensorMaps); nosym = true: the real ones without cube symmetry (only in the files of bh_a and xy_h1.5)
function load_model_pepos(name, β_obs; nosym = false)
    path = model_pepo_file(name)
    isfile(path) || error("No PEPO file $path: run development/initial_pepos/models_3D_CE_pepos.jl first (with CE_MODELS = $name, CE_PEPO_TRUNCATION = $PEPO_TRUNCATION)")
    f = JLD2.load(path)
    idx(β) = (i = findfirst(b -> isapprox(b, β; atol = 1.0e-10), f["beta"]); i === nothing ? error("β = $β is not in $path ($(f["beta"]))") : i)
    key = nosym ? "pepo3d_nosym" : "pepo3d"
    haskey(f, key) || error("$path has no $key")
    return [unpack_tensor(f[key][idx(β)]) for β in β_obs]
end

# The 2D tensors of the vbPEPS at the β of β_obs, packed: [(; O, M = [M1, M2], starts, start_steps)] with starts[j] the start state of this chipeps after
# start_steps[j] power steps (the start_steps of the file)
function load_model_bpeps_tensors(name, β_obs, chipeps)
    path = model_pepo_file(name)
    f = isfile(path) ? JLD2.load(path) : error("No PEPO file $path: run development/initial_pepos/models_3D_CE_pepos.jl first (with CE_MODELS = $name, CE_PEPO_TRUNCATION = $PEPO_TRUNCATION)")
    haskey(f, "O") || error("$path has no vbPEPS tensors (vbpeps = false for $name, or the file is older than this script)")
    k = findfirst(==(chipeps), f["chipeps"])
    k === nothing && error("chipeps = $chipeps has no start states in $path (chipeps = $(f["chipeps"])): add it to CHIPEPS of models_3D_CE_pepos.jl and run it again")
    check_start_steps(f, path)
    idx(β) = (i = findfirst(b -> isapprox(b, β; atol = 1.0e-10), f["beta"]); i === nothing ? error("β = $β is not in $path ($(f["beta"]))") : i)
    steps = f["start_steps"]
    return [(; O = f["O"][i], M = f["M"][i], starts = [f["psi_start"][j][k][i] for j in eachindex(steps)], start_steps = steps) for i in map(idx, β_obs)]
end
