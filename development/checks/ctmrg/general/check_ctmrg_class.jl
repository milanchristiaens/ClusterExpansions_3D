# Check of the class projectors of CTMRG3D (the bases of the two bonds of a class are matched), for :svd and :oblique with P = 0, on a random O without truncation.
# With matched bases every update is exact, so both class versions must give the same m after the W, S and D updates. Prints numbers and what they should be.

using ClusterExpansions, TensorKit, MPSKit, LinearAlgebra, Random, Printf
const CE = ClusterExpansions

# Build the O and M tensors
function OM(PEPO, σ)
    @tensor O[-1 -2 -3 -4 -5 -6] := twist(PEPO, 2)[1 1; -1 -2 -3 -4 -5 -6]
    O = flip(permute(O, ((), (1, 2, 3, 4, 5, 6))), [4 5 6])
    @tensor M[-1 -2 -3 -4 -5 -6] := twist(PEPO, 2)[1 2; -1 -2 -3 -4 -5 -6] * σ[2; 1]
    M = flip(permute(M, ((), (1, 2, 3, 4, 5, 6))), [4 5 6])
    return O, M
end

println("===== Class projectors: no truncation, m at the start, after W, after S and after D =====")
TR = trunctol(; rtol = 1e-12)
for T in (Float64, ComplexF64)
    Random.seed!(7)
    V = ℂ^2
    PEPO = randn(T, V ⊗ V' ← V ⊗ V ⊗ V ⊗ V' ⊗ V' ⊗ V')
    O, M = OM(PEPO, TensorMap(T[1 0; 0 -1], V ← V))
    # Helper: Calculate the expectation value given env
    mval(env) = CE.contract_onesite(env, M) / CE.contract_onesite(env, O)
    # For all 4 variants
    for (lab, proj, Pexp, class) in (("svd P=0", :svd, 0.0, false), ("oblique", :oblique, 0.0, false), ("svd P=0, class", :svd, 0.0, true), ("oblique, class", :oblique, 0.0, true))
        # Build initial environment, seed 1
        env = CE.CTMRG3D(O; trunc_env = TR, trunc_bpeps = TR, Vbp = ℂ^2, Vv = ℂ^2, init = :random, init_seed = 1, projectors = proj,
                         projector_exponent = Pexp, class_projectors = class)
        # obs
        ms = [mval(env)]

        # Perform partial update + obs
        CE.partial_ctmrgstep(env); push!(ms, mval(env))
        # Perform extra partial update on S + obs
        CE.rot_ud_90(env); CE.partial_ctmrgstep(env); foreach(_ -> CE.rot_ud_90(env), 1:3); push!(ms, mval(env))
        # Perform extra partial update on D + obs
        CE.rot_ns_90(env); CE.partial_ctmrgstep(env); foreach(_ -> CE.rot_ns_90(env), 1:3); push!(ms, mval(env))

        # Print the 4 obs
        println(@sprintf("  %-10s %-15s %s", T, lab, join(map(x -> @sprintf("%.10f%+.10fi", real(x), imag(x)), ms), "  ")))
    end
end
println("  expected: the two class rows equal each other (also after S and D); the original rows differ after S and D (the bases do not match)")
