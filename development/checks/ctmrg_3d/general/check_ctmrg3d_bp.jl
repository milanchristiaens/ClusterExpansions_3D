# Check of the belief propagation fixed point on the classical Ising model. BP is exact on the Bethe lattice with six neighbours, where the magnetization is known.
# We compare it with BP on the exact network, on the exact PEPO and on the PEPO of the cluster expansion. Prints numbers and what they should be.

using ClusterExpansions, TensorKit, MPSKit, LinearAlgebra, Printf, JLD2
const CE = ClusterExpansions
include(joinpath(@__DIR__, "..", "..", "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "initial_pepos", "pepos.jl"))

# ---------------- settings ----------------
const BP_BETAS = [0.15, 0.19, 0.21, 0.23, 0.25, 0.35]
# ------------------------------------------

# Build the O and M tensors
function OM(PEPO, σ)
    @tensor O[-1 -2 -3 -4 -5 -6] := twist(PEPO, 2)[1 1; -1 -2 -3 -4 -5 -6]
    O = flip(permute(O, ((), (1, 2, 3, 4, 5, 6))), [4 5 6])
    @tensor M[-1 -2 -3 -4 -5 -6] := twist(PEPO, 2)[1 2; -1 -2 -3 -4 -5 -6] * σ[2; 1]
    M = flip(permute(M, ((), (1, 2, 3, 4, 5, 6))), [4 5 6])
    return O, M
end

println("===== Belief propagation =====")
σz = TensorMap([1.0 0.0; 0.0 -1.0], ℂ^2 ← ℂ^2)
# Define the exact Ising network, and get exact O and M
function exact_OM(β, spaceO)
    W = [exp(β) exp(-β); exp(-β) exp(β)]
    F = eigen(Symmetric(W)); Q = F.vectors * Diagonal(sqrt.(F.values)) * F.vectors'
    o = zeros(2, 2, 2, 2, 2, 2); m = zeros(2, 2, 2, 2, 2, 2)
    for I in CartesianIndices(o), s in 1:2
        w = prod(Q[s, I[k]] for k in 1:6)
        o[I] += w; m[I] += (s == 1 ? 1.0 : -1.0) * w
    end
    return TensorMap(o, spaceO), TensorMap(m, spaceO)
end
for β in BP_BETAS
    # the exact PEPO (D = 2) and the CE PEPO with D = 3
    P2 = only(load_pepos("tfim_g0", [β])); P3 = only(load_pepos("tfim_g0_D3", [β]))
    Oce, _ = OM(P2, σz)
    Oex, Mex = exact_OM(β, space(Oce))
    # Calculate the exact BP fixed point and obs
    μ, ϵ = bp_fixed_point(Oex)
    mex = bp_expectation_value(Oex, Mex, μ)
    println(@sprintf("  β %.2f  Bethe (analytic) %.6f | BP exact network %.6f (%d it) | BP exact PEPO: %.6f, CE PEPO D_CE 3: %.6f", β, bethe_ising_magnetization(β),
                     abs(mex), length(ϵ), abs(only(bp_expectation_value(P2, [σz]))), abs(only(bp_expectation_value(P3, [σz])))))
end
println("  expected: Bethe = BP exact network to 6 digits; the CE PEPO within about 1e-3 of it (CE/Δβ error)")
