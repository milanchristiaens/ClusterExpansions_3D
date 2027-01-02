# The magnetization of the classical Ising model on the cubic lattice, H = -J Σ σᶻσᶻ. Its PEPO is known exactly, so the only error is that of the contraction.
# We compare five ways to contract the network: BP, CTMRG3D with two kinds of projectors, the octant and the vbPEPS.
# The reference is the fit of Talapov and Blöte to their Monte Carlo, J. Phys. A 29, 5727 (1996).

using ClusterExpansions, TensorKit, TensorKitTensors, MPSKit, PEPSKit
using LinearAlgebra, Plots, Printf, Random

# ======================================================================================================================
# Settings
# ======================================================================================================================
const J = 1.0
const βs = [0.20, 0.21, 0.215, 0.22, 0.225, 0.23, 0.25, 0.30]
const RAM_GIB = 3.0                      # memory of the contraction of the observables in CTMRG3D
const VBPEPS_SECONDS = 60                # the vbPEPS stops after this time per β, which it only needs close to βc
# ======================================================================================================================
Random.seed!(1)
const sz = SpinOperators.σᶻ(Float64, Trivial)

# ----------------------------------------------------------------------------------------------------------------------
# 1. The exact PEPO
# ----------------------------------------------------------------------------------------------------------------------
# All terms commute, so e^{-βH} is a product of bond weights e^{βJ s t} = Σ_k Q[s, k] Q[t, k]. We put one Q on each of the six legs of a site (UP, NORTH, EAST, DOWN, SOUTH, WEST)
function exact_pepo(β)
    c, s = sqrt(cosh(β * J)), sqrt(sinh(β * J))
    Q = [c s; c -s]
    O = zeros(2, 2, 2, 2, 2, 2, 2, 2)
    for p in 1:2, k in CartesianIndices((2, 2, 2, 2, 2, 2))
        O[p, p, k] = prod(Q[p, i] for i in Tuple(k))
    end
    V = ℂ^2
    return TensorMap(O, V ⊗ V' ← V ⊗ V ⊗ V ⊗ V' ⊗ V' ⊗ V')
end
PEPOs = exact_pepo.(βs)

# ----------------------------------------------------------------------------------------------------------------------
# 2. The algorithms: each one gives ⟨σᶻ⟩ of a PEPO; the second entry is its colour in the figure
# ----------------------------------------------------------------------------------------------------------------------
# CTMRG3D and the octant with the bond dimensions (χenv, χpeps), from the BP start
ctmrg(PEPO, χenv, χpeps; kwargs...) = only(MPSKit.expectation_value(PEPO, [sz], ℂ^χpeps, ℂ^χenv; ram_gib = RAM_GIB, kwargs...))
# the boundary PEPS, with the symmetry of the square layer
vbpeps(PEPO, χenv, χpeps) = only(bpeps_expectation_value(PEPO, [sz], ℂ^χpeps, ℂ^χenv; init = :bp, boundary_alg_type = C4vCTMRG, symmetrization = RotateReflect(),
                                                         optimizer_tol = 3.0e-5, optimizer_maxiter = 1000, max_seconds = VBPEPS_SECONDS))
algorithms = [
    ("BP", :gray, PEPO -> only(bp_expectation_value(PEPO, [sz]))),
    ("SVD (12,4)", :royalblue, PEPO -> ctmrg(PEPO, 12, 4; projectors = :svd, maxiter = 300, tol = 1.0e-7)),
    ("Oblique, class (6,2)", :darkorange, PEPO -> ctmrg(PEPO, 6, 2; projectors = :oblique, class_projectors = true, west_updates = :auto, miniter = 100, maxiter = 300, tol = 1.0e-7, stagnation_window = 20)),
    ("Octant (12,4)", :purple, PEPO -> ctmrg(PEPO, 12, 4; ctm_alg = CTMRG3DOctant, maxiter = 1000, tol = 1.0e-6)),
    ("VbPEPS (12,3)", :darkgreen, PEPO -> vbpeps(PEPO, 12, 3)),
]

# ----------------------------------------------------------------------------------------------------------------------
# 3. The runs, each algorithm first once without using the result, so that its time does not contain the compilation
# ----------------------------------------------------------------------------------------------------------------------
results = map(algorithms) do (name, _, contract)
    @printf("\n%s, compilation: %.0f s\n", name, @elapsed contract(PEPOs[end]))
    seconds = 0.0
    ms = map(βs, PEPOs) do β, PEPO
        t = @elapsed m = abs(contract(PEPO))
        @printf("  β = %.3f: |⟨σᶻ⟩| = %.5f, %.1f s\n", β, m, t)
        seconds += t
        m
    end
    (ms, seconds)
end

# ----------------------------------------------------------------------------------------------------------------------
# 4. The reference and the figure
# ----------------------------------------------------------------------------------------------------------------------
const βc = 0.2216544 / J
function reference(β)
    β <= βc && return 0.0
    t = 1 - βc / β
    return t^0.32694109 * (1.6919045 - 0.34357731 * t^0.50842026 - 0.42572366 * t)
end

minutes(seconds) = seconds < 3 ? "< 0.1 min" : @sprintf("%.1f min", seconds / 60)
style(name, color) = name == "BP" ? (; color, linestyle = :dash) : (; color, marker = :circle, markersize = 3, markerstrokewidth = 0)
fine = sort([range(βs[1], βs[end]; length = 300); βc .* (1 .+ 10 .^ range(-7, -2; length = 50))])
p1 = plot(fine, reference.(fine); color = :black, label = "Talapov-Blöte", xlabel = "β", ylabel = "|⟨σᶻ⟩|", title = "Classical Ising model", legend = :bottomright)
p2 = plot(; xlabel = "β", ylabel = "|⟨σᶻ⟩| - Talapov-Blöte", title = "Difference with the reference", legend = false)
plot!(p2, [βs[1], βs[end]], [0.0, 0.0]; color = :black)
for ((name, color, _), (ms, seconds)) in zip(algorithms, results)
    plot!(p1, βs, ms; style(name, color)..., label = "$name, $(minutes(seconds))")
    plot!(p2, βs, ms .- reference.(βs); style(name, color)...)
end
foreach(p -> vline!(p, [βc]; color = :gray, linestyle = :dot, label = "βc"), (p1, p2))
path = joinpath(mkpath(joinpath(@__DIR__, "figures")), "classical_ising.pdf")
savefig(plot(p1, p2; layout = (1, 2), size = (1200, 480), margin = 6Plots.mm), path)
println("\nsaved ", path)
