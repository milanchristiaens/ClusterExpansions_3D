# The transverse-field Ising model on the cubic lattice, H = -J Σ σᶻσᶻ - gJ Σ σˣ, at a finite temperature. Here the PEPO of ρ(β) is not known: we make it with a cluster expansion
# of one small time step and an imaginary time evolution, and then contract it with BP, the octant and the vbPEPS.
# The reference is our quantum Monte Carlo.

using ClusterExpansions, TensorKit, TensorKitTensors, MPSKit, PEPSKit
using LinearAlgebra, Plots, Printf, Random

# ======================================================================================================================
# Settings
# ======================================================================================================================
const J, g = 1.0, 4.5
const βs = [0.32, 0.34, 0.36, 0.38, 0.39, 0.41, 0.45, 0.55]
const Δβ = 0.02                          # the time step
const D_LAYER, D, D_CE = 2, 6, 3         # the bond dimensions of one time step, of the evolution and of the final PEPO
const RAM_GIB = 3.0                      # memory of the contraction of the observables in CTMRG3D
const VBPEPS_SECONDS = 60                # the vbPEPS stops after this time per β, which it only needs close to βc
# ======================================================================================================================
Random.seed!(1)
const sz, sx = SpinOperators.σᶻ(Float64, Trivial), SpinOperators.σˣ(Float64, Trivial)

# ----------------------------------------------------------------------------------------------------------------------
# 1. The PEPO of ρ(β): cluster expansion, time evolution and cut to D_CE
# ----------------------------------------------------------------------------------------------------------------------
# the cluster expansion of e^{-Δβ H}, with the symmetry of the cube (all six legs equal)
ce = ising_operators(J, g, 0.0; T = BigFloat, symmetry = "Oh")
step_pepo(dβ) = evolution_operator_cubic(ce, dβ; T_conv = Float64)
# the largest directions of every leg are enough for one small time step, and make the products cheaper
layer(dβ) = first(approximate_state((step_pepo(dβ), step_pepo(0.0)), NoEnvTruncation(truncrank(D_LAYER)); rot_invariance = true))
# BP(β): one evolution per β, where every cut uses the BP environment at this β and keeps both observables. flip reverses the order parameter. The last cut takes its directions from the octant
alg = FinalEnvTruncation(D; flip = [0.0 1.0; 1.0 0.0])
t = @elapsed PEPOs = evolve_final(layer, βs, Δβ, D_CE, alg; rot = true, ops = [convert(Array, sz), convert(Array, sx)], octant = true)
@printf("time evolution of %d β: %.0f s\n", length(βs), t)

# ----------------------------------------------------------------------------------------------------------------------
# 2. The algorithms: each one gives ⟨σᶻ⟩ and ⟨σˣ⟩ of a PEPO; the second entry is its colour in the figure
# ----------------------------------------------------------------------------------------------------------------------
# the octant of CTMRG3D, for a PEPO with cube symmetry, with the bond dimensions (χenv, χpeps), from the BP start
octant(PEPO, χenv, χpeps) = MPSKit.expectation_value(PEPO, [sz, sx], ℂ^χpeps, ℂ^χenv; ctm_alg = CTMRG3DOctant, maxiter = 1000, tol = 1.0e-6, ram_gib = RAM_GIB)
# the boundary PEPS, with the symmetry of the square layer
vbpeps(PEPO, χenv, χpeps) = bpeps_expectation_value(PEPO, [sz, sx], ℂ^χpeps, ℂ^χenv; init = :bp, boundary_alg_type = C4vCTMRG, symmetrization = RotateReflect(),
                                                    optimizer_tol = 3.0e-5, optimizer_maxiter = 1000, max_seconds = VBPEPS_SECONDS)
algorithms = [
    ("BP", :gray, PEPO -> bp_expectation_value(PEPO, [sz, sx])),
    ("Octant (10,4)", :purple, PEPO -> octant(PEPO, 10, 4)),
    ("VbPEPS (12,3)", :darkgreen, PEPO -> vbpeps(PEPO, 12, 3)),
]

# ----------------------------------------------------------------------------------------------------------------------
# 3. The runs, each algorithm first once without using the result, for the compilation
# ----------------------------------------------------------------------------------------------------------------------
results = map(algorithms) do (name, _, contract)
    @printf("\n%s, compilation: %.0f s\n", name, @elapsed contract(PEPOs[end]))
    map(βs, PEPOs) do β, PEPO
        t = @elapsed (mz, mx) = real.(contract(PEPO))
        @printf("  β = %.2f: |⟨σᶻ⟩| = %.5f, ⟨σˣ⟩ = %.5f, %.1f s\n", β, abs(mz), mx, t)
        (abs(mz), mx)
    end
end

# ----------------------------------------------------------------------------------------------------------------------
# 4. The reference and the figure
# ----------------------------------------------------------------------------------------------------------------------
const βc = 0.3831
# (β, |⟨σᶻ⟩|, ⟨σˣ⟩), errors below 2e-4; below βc there is no order
const QMC = [(0.32, 0.0, 0.82314), (0.34, 0.0, 0.83482), (0.36, 0.0, 0.84361), (0.38, 0.0, 0.84877), (0.39, 0.24586, 0.84249), (0.41, 0.36622, 0.83270), (0.45, 0.45732, 0.82199), (0.55, 0.53191, 0.81064)]

style(name, color) = name == "BP" ? (; color, linestyle = :dash) : (; color, marker = :circle, markersize = 3, markerstrokewidth = 0)
panels = map(((1, "|⟨σᶻ⟩|"), (2, "⟨σˣ⟩"))) do (k, observable)
    qmc = getindex.(QMC, k + 1)
    p = plot(; xlabel = "β", ylabel = observable, title = "Transverse-field Ising model, g = $g", legend = k == 1 ? :topleft : false)
    d = plot(; xlabel = "β", ylabel = "$observable - QMC", title = "Difference with QMC", legend = false)
    scatter!(p, first.(QMC), qmc; color = :black, marker = :square, markersize = 4, label = "QMC")
    plot!(d, [βs[1], βs[end]], [0.0, 0.0]; color = :black)
    for ((name, color, _), values) in zip(algorithms, results)
        plot!(p, βs, getindex.(values, k); style(name, color)..., label = name)
        plot!(d, βs, getindex.(values, k) .- qmc; style(name, color)...)
    end
    foreach(x -> vline!(x, [βc]; color = :gray, linestyle = :dot, label = "βc"), (p, d))
    (p, d)
end
path = joinpath(mkpath(joinpath(@__DIR__, "figures")), "transverse_field_ising.pdf")
savefig(plot(panels[1]..., panels[2]...; layout = (2, 2), size = (1200, 900), margin = 6Plots.mm), path)
println("\nsaved ", path)
