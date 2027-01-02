# The transverse-field Ising model of square layers that are coupled more weakly along z, H = -J Σ_xy σᶻσᶻ - Jz Σ_z σᶻσᶻ - gJ Σ σˣ. Its PEPO only has the symmetry of a square layer,
# so we cannot use the octant with cube symmetry. We contract it with BP, the general octant and the vbPEPS.
# The reference is our quantum Monte Carlo.

using ClusterExpansions, TensorKit, TensorKitTensors, MPSKit, PEPSKit
using LinearAlgebra, Plots, Printf, Random

# ======================================================================================================================
# Settings
# ======================================================================================================================
const J, Jz, g = 1.0, 0.5, 3.5
const βs = [0.36, 0.38, 0.39, 0.41, 0.43, 0.45, 0.60]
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
# the cluster expansion of e^{-Δβ H}: one expansion per plane
ce = ising_operators((J, J, Jz), g * J)
step_pepo(dβ) = evolution_operator_cubic(ce, dβ; T_conv = Float64)
# the largest directions of every leg are enough for one small time step, and make the products cheaper
layer(dβ) = first(approximate_state((step_pepo(dβ), step_pepo(0.0)), NoEnvTruncation(truncrank(D_LAYER)); rot_invariance = :layer))
# BP(β): one evolution per β, where every cut uses the BP environment at this β and keeps both observables. flip reverses the order parameter
alg = FinalEnvTruncation(D; flip = [0.0 1.0; 1.0 0.0])
evolve(βs, Δβ) = evolve_final(layer, βs, Δβ, D_CE, alg; rot = :layer, ops = [convert(Array, sz), convert(Array, sx)])
# first once with a few large steps, so that the time does not contain the compilation
@printf("time evolution, compilation: %.0f s\n", @elapsed evolve(βs[end:end], βs[end] / 4.5))
evolution_seconds = @elapsed PEPOs = evolve(βs, Δβ)
@printf("time evolution of %d β: %.0f s\n", length(βs), evolution_seconds)

# ----------------------------------------------------------------------------------------------------------------------
# 2. The algorithms: each one gives ⟨σᶻ⟩ and ⟨σˣ⟩ of a PEPO; the second entry is its colour in the figure
# ----------------------------------------------------------------------------------------------------------------------
# the octant of CTMRG3D without cube symmetry, with the bond dimensions (χenv, χpeps), from the BP start
octant(PEPO, χenv, χpeps) = MPSKit.expectation_value(PEPO, [sz, sx], ℂ^χpeps, ℂ^χenv; ctm_alg = CTMRG3DOctantGeneral, maxiter = 1000, tol = 1.0e-6, ram_gib = RAM_GIB)
# the boundary PEPS, with the symmetry of the square layer
vbpeps(PEPO, χenv, χpeps) = bpeps_expectation_value(PEPO, [sz, sx], ℂ^χpeps, ℂ^χenv; init = :bp, boundary_alg_type = C4vCTMRG, symmetrization = RotateReflect(),
                                                    optimizer_tol = 3.0e-5, optimizer_maxiter = 1000, max_seconds = VBPEPS_SECONDS)
algorithms = [
    ("BP", :gray, PEPO -> bp_expectation_value(PEPO, [sz, sx])),
    ("Octant, general (6,3)", :mediumorchid, PEPO -> octant(PEPO, 6, 3)),
    ("VbPEPS (12,3)", :darkgreen, PEPO -> vbpeps(PEPO, 12, 3)),
]

# ----------------------------------------------------------------------------------------------------------------------
# 3. The runs, each algorithm first once without using the result, so that its time does not contain the compilation
# ----------------------------------------------------------------------------------------------------------------------
results = map(algorithms) do (name, _, contract)
    @printf("\n%s, compilation: %.0f s\n", name, @elapsed contract(PEPOs[end]))
    seconds = 0.0
    values = map(βs, PEPOs) do β, PEPO
        t = @elapsed (mz, mx) = real.(contract(PEPO))
        @printf("  β = %.2f: |⟨σᶻ⟩| = %.5f, ⟨σˣ⟩ = %.5f, %.1f s\n", β, abs(mz), mx, t)
        seconds += t
        (abs(mz), mx)
    end
    (values, seconds)
end

# ----------------------------------------------------------------------------------------------------------------------
# 4. The reference and the figure
# ----------------------------------------------------------------------------------------------------------------------
const βc = 0.420939
# (|⟨σᶻ⟩|, ⟨σˣ⟩) of our quantum Monte Carlo, as continuous lines through its points: the order with the critical exponents of the 3D Ising model, and ⟨σˣ⟩ on both sides of βc.
# The lines are within 5e-4 of all points
function reference(β)
    t = 1 - βc / β
    s = abs(t)
    order = t <= 0 ? 0.0 : s^0.326419 * (1.06752 - 0.10845s^0.522674 - 0.38673s)
    field = 0.79927 + (t <= 0 ? 0.45629s^0.89 - 0.71558s + 0.07524s^2 : -0.52039s^0.89 + 0.41142s + 0.11792s^2)
    return (order, field)
end

minutes(seconds) = seconds < 3 ? "< 0.1" : @sprintf("%.1f", seconds / 60)
style(name, color) = name == "BP" ? (; color, linestyle = :dash) : (; color, marker = :circle, markersize = 3, markerstrokewidth = 0)
fine = sort([range(βs[1], βs[end]; length = 300); βc .* (1 .+ 10 .^ range(-7, -2; length = 50))])
panels = map(((1, "|⟨σᶻ⟩|"), (2, "⟨σˣ⟩"))) do (k, observable)
    p = plot(; xlabel = "β", ylabel = observable, title = "Layered Ising model, g = $g, Jz = $Jz J", legend = k == 1 ? :bottomright : false,
             legend_title = "time: contraction + evolution", legend_title_font_pointsize = 8)
    d = plot(; xlabel = "β", ylabel = "$observable - QMC", title = "Difference with QMC", legend = false)
    plot!(p, fine, getindex.(reference.(fine), k); color = :black, label = "QMC")
    plot!(d, [βs[1], βs[end]], [0.0, 0.0]; color = :black)
    for ((name, color, _), (values, seconds)) in zip(algorithms, results)
        plot!(p, βs, getindex.(values, k); style(name, color)..., label = "$name, $(minutes(seconds)) + $(minutes(evolution_seconds)) min")
        plot!(d, βs, getindex.(values, k) .- getindex.(reference.(βs), k); style(name, color)...)
    end
    foreach(x -> vline!(x, [βc]; color = :gray, linestyle = :dot, label = "βc"), (p, d))
    (p, d)
end
path = joinpath(mkpath(joinpath(@__DIR__, "figures")), "layered_ising.pdf")
savefig(plot(panels[1]..., panels[2]...; layout = (2, 2), size = (1200, 900), margin = 6Plots.mm), path)
println("\nsaved ", path)
