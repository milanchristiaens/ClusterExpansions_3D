# All models of our simulations: the Hamiltonian (cluster expansion), the two observables, the β lists, βc, the universality class and the bond dimension D_CE of the PEPO.
# Every script reads its model from here by name, so a new model is one new entry of MODELS. The classical Ising model (tfim_g0) is a model as the others; only its PEPO is known exactly.
# The PEPOs themselves are made and read with pepos.jl.

# kind :ising: H = -J Σ σᶻσᶻ - g J Σ σˣ (ising_operators); observables σᶻ and σˣ.
# With Jz the bonds along z have the coupling Jz instead of J (layers coupled along z): no cube symmetry, so every plane has its own 2D cluster expansion and the PEPO keeps the symmetry of a
# square layer (rot_invariance = :layer). CTMRG3D, CTMRG3DOctantGeneral, BP and vbPEPS (layer by layer along z) can use it, CTMRG3DOctant cannot.
# With Jd there is an extra bond with this coupling along one diagonal of every layer: for Jd = J stacked triangular planes. Only UP <-> DOWN is then still a symmetry of O, so of our methods we only use the
# vbPEPS, with a boundary CTMRG without symmetry (ising_tri, the model of the check of the extra term of the gradient).
# kind :bose_hubbard: H = -t Σ (b†b + h.c.) + U/2 Σ n(n-1) - μ Σ n + δ Σ (b† + b) with at most `cutoff` bosons per site (bose_hubbard_operators); observables n and
# (b + b†)/2 (ρ = ⟨n⟩, ρs = ⟨(b + b†)/2⟩², the field δ makes ⟨b⟩ real). The hopping b†b + bb† = (xx + pp)/2 with x = b + b† and p = i(b - b†), so in a cube-symmetric PEPO the x legs are real and
# the p legs imaginary (symmetry "Oh" with complex numbers). After the trace over the physical legs O is real again (terms with an odd number of p legs cancel), so at D_CE = 3 the
# contraction only needs the real part of the PEPO (real_part_pepo). A start from random tensors can order in any direction of the phase of b and then turns only slowly, so for these
# models BP starts from the first basis vector on every leg (model_init). The same PEPO in real numbers without cube symmetry is nosym_pepo: its legs carry b† and b themselves.
# kind :xy: hard-core bosons at half filling (μ = 0) written as spins: b† = S⁺, so H = -2t Σ (SˣSˣ + SʸSʸ) + 2δ Σ Sˣ; we rotate the axes (x, y, z) -> (z, x, y),
# which gives H = -2t Σ (SᶻSᶻ + SˣSˣ) + 2δ Σ Sᶻ (heisenberg_operators): real and cube symmetric. Observables Sᶻ = Re⟨b⟩ and Sˣ = -Im⟨b⟩ (ρs = ⟨Sᶻ⟩² + ⟨Sˣ⟩²; ρ = 1/2).
# kind :xxz: H = Jxy Σ (SˣSˣ + SʸSʸ) + Jz Σ SᶻSᶻ, antiferromagnetic, with a rotation by π around y on one sublattice: H = -Jxy Σ SˣSˣ + Jxy Σ SʸSʸ - Jz Σ SᶻSᶻ + 2δ Σ Sᶻ.
# Every bond term is then positive in real numbers (SʸSʸ = -(iSʸ)(iSʸ)), so O is real and cube symmetric, and ⟨Sᶻ⟩, ⟨Sˣ⟩ are the staggered magnetizations. heis_af: D_CE = 4, 1 and the three spin operators.
# kind :xy_field: H = -J Σ (SˣSˣ + SʸSʸ) - h Σ Sᶻ + 2δ Σ Sˣ, hard-core bosons away from half filling: complex O as :bose_hubbard. Observables Sᶻ (magnetization along the field) and Sˣ (the order).
# beta_c: our estimate of the true βc (the dotted line of the figures, and the start of the fit of the extrapolation): for tfim_g2, g3.5 and g4.5 the fit of our QMC with the critical exponents
# (critical_fit of references.jl), for tfim_layer the crossing of the Binder cumulant of tfim_3d_qmc.jl at L = 16, 24, 32 and 48,
# for bh_b the QMC value Tc = 2.0169 t (Carrasquilla and Rigol, PRA 86, 043629 (2012)), for bh_a that value for the effective hard-core bosons between
# n = 1 and n = 2 (hopping 2t at μ = U, corrections of order t/U), for heis_af Tc = 0.946 J (Sandvik, PRL 80, 5196 (1998)), for xxz_d2 and xy_h1.5 the crossings of
# xxz_3d_qmc.jl at L = 6, 10 and 14; betas: the β of the observations, from just below the BP βc to above beta_c;
# betas_high: two β deep in the ordered phase (about 1.5 and 2 times beta_c), to see whether BP and the other methods meet again at low temperature;
# betas_near (optional): the β around βc for the extrapolation, otherwise those of near_betas; betas_spread (optional): the β of the comparison of the algorithms, when the results also have other β
# (tfim_g0: very close to βc, tfim_g4.5: those of the exponent check), otherwise betas and betas_high; class: the universality class (EXPONENTS), for the extrapolation;
# D_CE, D_evolve: cuts between two groups of equal singular values of the bond (a cut inside a group breaks the symmetry of the model): 1 + 2 + 2 + 3 + 2 for bh_a, bh_b and xy_h1.5,
# 1 + 3 + 3 + 3 for heis_af, 1 + 1 + 2 + 1 + 2 + 1 + 2 for xxz_d2; for the Ising models the fourth and fifth value are nearly equal. The method local_bp can also cut inside a group
# with one leading direction (D_CE = 3 of xxz_d2), but not inside the 1 + 3 of heis_af. bh_a and xy_h1.5: D_CE = 3, only there the traced O is real
# dbeta: the Δβ of the checks that compare the methods of the evolution; that of the long runs is in BP_BETA
# method (optional): that of the PEPO of the runs, otherwise bp_beta. heis_af: bp_beta_D10, because D_beta = 9 cuts inside a group
# exact = true (tfim_g0): the PEPO is exact at D_CE = 2 (no time steps, so any β); betas_pepo: more β in its PEPO file. With another D_CE (tfim_g0_D3) it is evolved as for the other models
const MODELS = Dict(
    "tfim_g0"   => (; kind = :ising, class = :ising, exact = true, J = 1.0, g = 0.0, D_CE = 2, D_evolve = 4, method = "local", dbeta = 0.0025, beta_c = 0.2216546,
                    betas = [0.21, 0.22, 0.221, 0.2217, 0.2222, 0.2225, 0.2235, 0.225, 0.23, 0.25], betas_high = [0.30, 0.35],
                    betas_near = [0.2205, 0.2208, 0.221, 0.2212, 0.2214, 0.2215, 0.2216, 0.2217, 0.2218, 0.222, 0.2223, 0.2225, 0.223, 0.224, 0.225, 0.2275, 0.23],
                    betas_spread = [0.195, 0.20, 0.205, 0.21, 0.215, 0.22, 0.225, 0.23, 0.24, 0.25, 0.30, 0.35],
                    betas_pepo = [0.15, 0.19, 0.195, 0.20, 0.205, 0.215, 0.2175, 0.2205, 0.2208, 0.24]),
    "tfim_g2"   => (; kind = :ising, class = :ising, J = 1.0, g = 2.0, D_CE = 3, D_evolve = 6, dbeta = 0.005, beta_c = 0.2362,
                    betas = [0.205, 0.215, 0.225, 0.23, 0.235, 0.24, 0.245, 0.25, 0.26, 0.27], betas_high = [0.35, 0.45],
                    betas_near = [0.235, 0.2354, 0.2357, 0.2359, 0.2361, 0.2371, 0.2375, 0.238, 0.2383, 0.2385, 0.2387, 0.239, 0.2395, 0.2399, 0.2409, 0.2423, 0.2447, 0.248]),
    "tfim_g3.5" => (; kind = :ising, class = :ising, J = 1.0, g = 3.5, D_CE = 3, D_evolve = 6, dbeta = 0.005, beta_c = 0.2814,
                    betas = [0.24, 0.25, 0.26, 0.27, 0.275, 0.28, 0.285, 0.29, 0.30, 0.33], betas_high = [0.42, 0.55],
                    betas_near = [0.2798, 0.2802, 0.2805, 0.2809, 0.2812, 0.2815, 0.282, 0.2823, 0.2826, 0.2829, 0.2832, 0.2837, 0.2843, 0.2854, 0.2871, 0.2899, 0.2939]),
    "tfim_g4.5" => (; kind = :ising, class = :ising, J = 1.0, g = 4.5, D_CE = 3, D_evolve = 6, dbeta = 0.005, beta_c = 0.3831,
                    betas = [0.30, 0.31, 0.32, 0.34, 0.36, 0.37, 0.38, 0.39, 0.41, 0.45], betas_high = [0.55, 0.75],
                    betas_spread = [0.30, 0.31, 0.32, 0.34, 0.36, 0.37, 0.38, 0.39, 0.41, 0.45, 0.55, 0.75],
                    betas_near = [0.3807, 0.3815, 0.3822, 0.3826, 0.383, 0.3837, 0.3841, 0.3845, 0.3849, 0.3853, 0.386, 0.3868, 0.3883, 0.3907, 0.3945, 0.3999]),
    # beta_c: a first estimate from a short Monte Carlo; the reference is classical_ising_3d_mc.jl with MC_JD = 1
    "ising_tri" => (; kind = :ising, class = :ising, exact = true, J = 1.0, Jd = 1.0, g = 0.0, D_CE = 2, D_evolve = 2, method = "local", dbeta = 0.0025, beta_c = 0.1615,
                    betas = [0.158, 0.163, 0.165, 0.175], betas_high = Float64[], betas_near = Float64[]),
    "tfim_layer" => (; kind = :ising, class = :ising, J = 1.0, Jz = 0.5, g = 3.5, D_CE = 3, D_evolve = 6, dbeta = 0.005, beta_c = 0.421,
                    betas = [0.35, 0.36, 0.37, 0.38, 0.39, 0.40, 0.41, 0.42, 0.43, 0.45], betas_high = [0.60, 0.80]),
    "bh_a"      => (; kind = :bose_hubbard, class = :xy, t = 1.0, U = 40.0, V = 0.0, μ = 40.0, δ = 0.002, cutoff = 2, D_CE = 3, D_evolve = 5, dbeta = 0.005, beta_c = 0.248,
                    betas = [0.19, 0.195, 0.20, 0.21, 0.22, 0.23, 0.24, 0.25, 0.26, 0.30], betas_high = [0.40, 0.50]),
    "bh_b"      => (; kind = :xy, class = :xy, t = 1.0, δ = 0.002, D_CE = 3, D_evolve = 10, dbeta = 0.005, beta_c = 0.496,
                    betas = [0.42, 0.44, 0.45, 0.46, 0.47, 0.48, 0.49, 0.50, 0.515, 0.525, 0.53], betas_high = [0.70, 0.90]),
    "heis_af"   => (; kind = :xxz, class = :heisenberg, Jxy = 1.0, Jz = 1.0, δ = 0.002, D_CE = 4, D_evolve = 10, method = "bp_beta_D10", dbeta = 0.01, beta_c = 1.057,
                    betas = [0.86, 0.90, 0.94, 0.98, 1.01, 1.04, 1.07, 1.10, 1.15, 1.25], betas_high = [1.5, 2.0]),
    "xxz_d2"    => (; kind = :xxz, class = :ising, Jxy = 1.0, Jz = 2.0, δ = 0.0, D_CE = 3, D_evolve = 10, dbeta = 0.005, beta_c = 0.454,
                    betas = [0.40, 0.41, 0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.49, 0.52], betas_high = [0.70, 0.90]),
    "xy_h1.5"   => (; kind = :xy_field, class = :xy, J = 1.0, h = 1.5, δ = 0.002, D_CE = 3, D_evolve = 8, dbeta = 0.01, beta_c = 1.151,
                    betas = [0.95, 1.0, 1.05, 1.08, 1.10, 1.12, 1.15, 1.2, 1.25, 1.35], betas_high = [1.7, 2.2]),
)

# The settings of the method bp_beta (PEPO_METHODS below), which makes the PEPOs of all long runs. The rule is the same for all models, only these numbers differ:
#   D_beta:  the bond dimension in the evolution: every cut goes back to it (also in bp_t)
#   D_layer: the bond dimension of the PEPO of one time step. What we leave out must be of order Δβ³, otherwise the error at the end goes as Δβ and not as Δβ². For spin 1/2, 4 keeps everything.
#            bh_a has terms of order Δβ² in all its 9 directions: 4 only keeps the largest ones, so a small error of order Δβ stays
#   D_CE:    that of the final PEPO after the last cut, in MODELS above
#   dbeta:   the time step Δβ, 50 to 150 steps up to βc
#   octant:  the last cut takes its directions from the octant instead of BP (only for a real PEPO with cube symmetry)
const BP_BETA = Dict(
    "tfim_g0"    => (; D_beta = 4, D_layer = 2, dbeta = 0.0025, octant = false),
    "ising_tri"  => (; D_beta = 2, D_layer = 2, dbeta = 0.0025, octant = false),
    "tfim_g2"    => (; D_beta = 6, D_layer = 2, dbeta = 0.0025, octant = true),
    "tfim_g3.5"  => (; D_beta = 6, D_layer = 2, dbeta = 0.0025, octant = true),
    "tfim_g4.5"  => (; D_beta = 6, D_layer = 2, dbeta = 0.0025, octant = true),
    "tfim_layer" => (; D_beta = 6, D_layer = 2, dbeta = 0.005,  octant = false),
    "bh_a"       => (; D_beta = 6, D_layer = 4, dbeta = 0.005,  octant = false),
    "bh_b"       => (; D_beta = 6, D_layer = 4, dbeta = 0.005,  octant = false),
    "heis_af"    => (; D_beta = 9, D_layer = 4, dbeta = 0.02,   octant = false),
    "xxz_d2"     => (; D_beta = 8, D_layer = 4, dbeta = 0.005,  octant = false),
    "xy_h1.5"    => (; D_beta = 9, D_layer = 4, dbeta = 0.01,   octant = false),
)

# (β, ν) of m ~ (β - βc)^β and ξ ~ |β - βc|^-ν in three dimensions: Ising (conformal bootstrap), XY and Heisenberg (Campostrini e.a., cond-mat/0010360 and cond-mat/0110336)
const EXPONENTS = Dict(:ising => (0.326419, 0.629971), :xy => (0.3485, 0.67155), :heisenberg => (0.3689, 0.7112))

# CE_PEPO_DBETA: another Δβ than that of BP_BETA (also the runs that read the PEPO file need it)
const PEPO_DBETA = get(ENV, "CE_PEPO_DBETA", "")
# <model>_D<D>: the same model with another D_CE, for example tfim_g4.5_D3
base_model(name) = haskey(MODELS, name) ? String(name) : String(replace(name, r"_D\d+$" => ""))
function model_settings(name)
    base = base_model(name)
    haskey(MODELS, base) || error("unknown model $name: the models are $(join(sort(collect(keys(MODELS))), ", ")), with _D<D_CE> behind the name for another D_CE")
    m = MODELS[base]
    D_CE = base == name ? m.D_CE : parse(Int, match(r"_D(\d+)$", name)[1])
    m = (; exact = false, method = "bp_beta", m..., D_CE, name = base, BP_BETA[base]...)
    m = (; m..., exact = m.exact && D_CE == m.D_CE && D_CE == MODELS[base].D_CE)
    return m.exact || isempty(PEPO_DBETA) ? m : (; m..., dbeta = parse(Float64, PEPO_DBETA))
end
# the settings with the Δβ of MODELS, not that of BP_BETA: for the checks that compare the methods of the evolution
evolution_settings(name) = (m = model_settings(name); (; m..., MODELS[m.name].dbeta))

# ----------------------------------------------------------------------------------------------------------------------
# The β lists
# ----------------------------------------------------------------------------------------------------------------------
# around βc, as fractions of βc: dense where the sets of bond dimensions order, wider above βc
const NEAR_T = [-0.010, -0.006, -0.004, -0.002, -0.001, 0.0, 0.001, 0.002, 0.004, 0.006, 0.010, 0.016, 0.026, 0.040]
near_betas(m) = get(m, :betas_near, round.(m.beta_c .* (1 .+ NEAR_T); digits = 4))
compare_betas(m) = sort(unique(vcat(m.betas, m.betas_high)))
spread_betas(m) = get(m, :betas_spread, compare_betas(m))
# all β of the PEPO file
pepo_betas(m) = sort(unique(vcat(compare_betas(m), near_betas(m), get(m, :betas_pepo, Float64[]))))
# The β of a job: compare (betas and betas_high), spread (the comparison of the algorithms), near (around βc), high, or a list separated by _
# CE_BETAS_PART = "i_n": only part i of n of them, for n jobs at the same time; every part takes each n-th β, so that all parts take about as long
function job_betas(m, s)
    betas = s == "compare" ? compare_betas(m) : s == "spread" ? spread_betas(m) : s == "near" ? near_betas(m) : s == "high" ? m.betas_high : sort(parse.(Float64, split(s, r"[_,; ]+"; keepempty = false)))
    part = get(ENV, "CE_BETAS_PART", "")
    isempty(part) && return betas
    i, n = parse.(Int, split(part, '_'))
    return betas[i:n:end]
end

# ----------------------------------------------------------------------------------------------------------------------
# The PEPO of a model: the way it is truncated, its name and its file
# ----------------------------------------------------------------------------------------------------------------------
# The ways to get ρ(β) with bond dimension D_CE. All but the first start from the evolution at the larger D_evolve with the local truncation (NoEnvTruncation) or from products of PEPOs.
#   local:      local truncation to D_CE at every time step
#   once:       evolution at D_evolve, one local truncation to D_CE at every β that we save
#   trace:      as once, but the cut uses the BP environment of Tr(O) (truncate_bp), the network of the observables
#   local_bp:   as trace, but with the response to the same operator on all sites and both signs of the order parameter: also for the complex PEPOs of bh_a and xy_h1.5
#   octant:     as local_bp, but the cut uses the environment of a small octant CTMRG instead of BP (truncate_octant); only for the real cube-symmetric PEPOs, so not for tfim_layer, bh_a and xy_h1.5
#   bp_t:       a BP cut at every time step (to D_beta), with the environment at the current temperature t, so one evolution gives all β (evolve_first); the last cut to D_CE is that of bp_beta; for all models
#   bp_beta:    as bp_t, but every cut uses the environment at the final β (evolve_final), so there is one evolution per β, and after every cut a factor keeps the observables; for all models
#   vbpeps:     as octant, but the cut uses the boundary PEPS of a vbPEPS run on the PEPO evolved at D_evolve (truncate_boundary); only for submit_check_imaginary_time_evolution.sh
#   steptrace:  the cut of trace at every time step (local truncation to D_evolve first)
#   double:     ρ(Δβ) squared up to β, with a local truncation to D_CE after every product
# trace, local_bp and steptrace may have the weight of the response behind their name, for example trace_w0.03 (otherwise TRACE_WEIGHT or UNIFORM_WEIGHT)
const PEPO_METHODS = ("local", "once", "trace", "local_bp", "octant", "bp_t", "bp_beta", "vbpeps", "steptrace", "double")
const TRACE_WEIGHT = 0.1
const UNIFORM_WEIGHT = 0.0001
# bp_beta may have the bond dimension of the evolution behind its name, for example bp_beta_D12 (otherwise D_beta); the first evolution, for the environment, stays at D_beta.
# bp_beta_bpcut, bp_beta_bpcut_D4: the last cut takes its directions from BP, also for the models with octant = true in BP_BETA: much faster for the cheap PEPOs
base_method(method) = replace(replace(method, r"^(trace|local_bp|steptrace)_w[0-9.]+$" => s"\1"), r"^bp_beta(_bpcut)?(_D[0-9]+)?$" => "bp_beta")
evolution_D(m, method) = (D = match(r"_D([0-9]+)$", method); max(m.D_CE, D === nothing ? m.D_beta : parse(Int, D[1])))
trace_weight(method) = (w = match(r"_w([0-9.]+)$", method); w === nothing ? (method == "local_bp" ? UNIFORM_WEIGHT : TRACE_WEIGHT) : parse(Float64, w[1]))
# CE_PEPO_TRUNCATION: one method for all models instead of that of the model (also the runs that read the PEPO file need it)
const PEPO_TRUNCATION = get(ENV, "CE_PEPO_TRUNCATION", "")
base_method(PEPO_TRUNCATION) in ("", PEPO_METHODS...) || error("CE_PEPO_TRUNCATION = $PEPO_TRUNCATION: use one of $(join(PEPO_METHODS, ", "))")

pepo_truncation(m) = m.exact ? "exact" : isempty(PEPO_TRUNCATION) ? m.method : PEPO_TRUNCATION
# The name of the PEPO in the file names and in the column pepo of the results, so that rows of different PEPOs are not mixed; D_CE has its own column
pepo_name(m) = m.exact ? "exact" : "$(pepo_truncation(m))_dbeta$(m.dbeta)"
const PEPO_DIR = normpath(joinpath(@__DIR__, "..", "..", "data", "pepos"))
pepo_file(name) = (m = model_settings(name); joinpath(PEPO_DIR, m.name, "D$(m.D_CE)_$(pepo_name(m)).jld2"))

# ----------------------------------------------------------------------------------------------------------------------
# The Hamiltonian and the observables
# ----------------------------------------------------------------------------------------------------------------------
is_layered(m) = m.kind === :ising && haskey(m, :Jz)
is_triangular(m) = haskey(m, :Jd)
model_rot_invariance(m) = is_layered(m) ? :layer : true
model_has_octant(m) = !is_layered(m) && !is_triangular(m) && !(m.kind in (:bose_hubbard, :xy_field))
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
# a rotation of the physical legs that reverses the order parameter and leaves H the same (up to the field δ), for the methods local_bp, octant, bp_t and bp_beta
flip_operator(m) = m.kind === :xy_field ? ComplexF64[1 0; 0 -1] : m.kind === :bose_hubbard ? [n == k ? ComplexF64((-1)^n) : 0.0im for n in 0:m.cutoff, k in 0:m.cutoff] : Float64[0 1; 1 0]
# The other symmetries of the legs for bp_beta (FinalEnvTruncation): keep leaves the order parameter the same, turn rotates it over 45 degrees, turn2 is the rotation around the z-axis of the
# antiferromagnets, which goes in the opposite direction on the other sublattice
function order_symmetries(m)
    keep, z_turn = [1.0 0; 0 -1], Matrix(Diagonal([cis(π / 8), cis(-π / 8)]))
    y_turn = [cos(π / 8) sin(π / 8); -sin(π / 8) cos(π / 8)]
    m.kind === :ising && return (;)
    m.kind === :xy && return (; keep, turn = y_turn)
    m.kind === :xxz && return (; keep, turn = m.Jxy == m.Jz ? y_turn : nothing, turn2 = z_turn, spin = true)
    return (; turn = m.kind === :xy_field ? z_turn : Matrix(Diagonal([cis(π / 4 * n) for n in 0:m.cutoff])))
end
model_observable_names(m) = m.kind === :ising ? ("sz", "sx") : m.kind in (:xy, :xxz, :xy_field) ? ("Sz", "Sx") : ("n", "b")

# The order parameter from the two observables of a row: |⟨σᶻ⟩|, |⟨b⟩|, |⟨Sˣ⟩|, or the length of ⟨S⟩
order_parameter(m, a, b) = m.kind === :ising ? abs(a) : m.kind in (:bose_hubbard, :xy_field) ? abs(b) : hypot(a, b)
order_label(m) = m.kind === :ising ? "|⟨σᶻ⟩|" : m.kind in (:bose_hubbard, :xy) ? "|⟨b⟩|" : m.kind === :xy_field ? "|⟨Sˣ⟩|" : "|⟨S⟩|"
# the largest order parameter that is possible: 1/2 for the spins 1/2
order_max(m) = m.kind in (:xxz, :xy, :xy_field) ? 0.5 : 1.0

# The start of the BP messages. A model that can order in any direction has the small field δ: from the first basis vector (no order yet) δ chooses the direction, while from a random start
# the order would have to turn towards δ first. The models that order up or down have no field: there random numbers choose the side
model_init(m) = get(m, :δ, 0.0) == 0 ? :random : :first
# the same for the BP start of CTMRG3D
ctmrg_init(m) = model_init(m) === :first ? :bp_first : :bp
# the models with a complex PEPO; for D_CE > 3 their traced O is complex too
has_complex_pepo(m) = m.kind in (:bose_hubbard, :xy_field)
