# The time evolution of our runs, BP(β): every cut uses the BP environment at the final β, and the last cut that of BP or of the octant. We contract the PEPO with BP.
# At g = 0 the magnetization must be that of the Bethe lattice, which is known exactly, so this tests the time steps. At g = 4.5 the last cut, from D = 6 to D_CE = 3, must keep the two observables.
using TensorKit
using TensorKitTensors
using ClusterExpansions
using Random
using Test

const sz, sx = SpinOperators.σᶻ(Float64, Trivial), SpinOperators.σˣ(Float64, Trivial)

function evolve(g, βs, Δβ; D, D_CE, octant = false)
    ce = ising_operators(1.0, g, 0.0; T = BigFloat, symmetry = "Oh")
    step_pepo(dβ) = evolution_operator_cubic(ce, dβ; T_conv = Float64)
    layer(dβ) = first(approximate_state((step_pepo(dβ), step_pepo(0.0)), NoEnvTruncation(truncrank(2)); rot_invariance = true))
    alg = FinalEnvTruncation(D; flip = [0.0 1.0; 1.0 0.0])
    return evolve_final(layer, βs, Δβ, D_CE, alg; rot = true, ops = [convert(Array, sz), convert(Array, sx)], octant)
end
observables(PEPO) = ((m, x) = real.(bp_expectation_value(PEPO, [sz, sx])); (abs(m), x))

@testset "g = 0: the Bethe lattice" begin
    Random.seed!(1)
    # below the transition, above it, and a β that is not a multiple of Δβ
    βs = [0.15, 0.25, 0.305]
    for (β, PEPO) in zip(βs, evolve(0.0, βs, 0.01; D = 4, D_CE = 2))
        m, bethe = first(observables(PEPO)), bethe_ising_magnetization(β)
        println("g = 0, β = $β: |⟨σᶻ⟩| $m, Bethe lattice $bethe")
        @test m ≈ bethe atol = 2.0e-3
    end
end

@testset "g = 4.5: the last cut to D_CE = 3" begin
    Random.seed!(1)
    β = 0.5
    evolved = observables(only(evolve(4.5, [β], 0.02; D = 6, D_CE = 6)))
    println("g = 4.5, β = $β, before the cut: |⟨σᶻ⟩| and ⟨σˣ⟩ $evolved")
    for octant in (false, true)
        cut = observables(only(evolve(4.5, [β], 0.02; D = 6, D_CE = 3, octant)))
        println("   after the cut with $(octant ? "the octant" : "BP"): $cut")
        @test all(isapprox.(cut, evolved; atol = 5.0e-3))
    end
end
