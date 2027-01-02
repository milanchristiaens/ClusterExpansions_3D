# Test of belief propagation (BP) on the classical 3D Ising model. BP is exact on the Bethe lattice with six neighbours, where the magnetization is known,
# so on the exact network it must give that value, below and above the transition of the Bethe lattice (β = 0.2027).
using TensorKit
using ClusterExpansions
using LinearAlgebra
using Test

# the exact PEPO of the Ising model: e^{β s t} = Σ_k Q[s, k] Q[t, k] on every bond
function ising_pepo(β)
    Q = [sqrt(cosh(β)) sqrt(sinh(β)); sqrt(cosh(β)) -sqrt(sinh(β))]
    arr = zeros(2, 2, 2, 2, 2, 2, 2, 2)
    for i in CartesianIndices((2, 2, 2, 2, 2, 2)), s in 1:2
        arr[s, s, i] = prod(Q[s, i[k]] for k in 1:6)
    end
    V = ℂ^2
    return TensorMap(arr, V ⊗ V' ← V ⊗ V ⊗ V ⊗ V' ⊗ V' ⊗ V')
end

@testset "BP = the Bethe lattice" begin
    sz = TensorMap([1.0 0.0; 0.0 -1.0], ℂ^2 ← ℂ^2)
    for β in (0.15, 0.19, 0.21, 0.23, 0.25, 0.35)
        m, bethe = abs(only(bp_expectation_value(ising_pepo(β), [sz]))), bethe_ising_magnetization(β)
        println("β = $β: BP $(round(m; digits = 10)), Bethe lattice $(round(bethe; digits = 10))")
        @test m ≈ bethe atol = 1.0e-7
    end
end
