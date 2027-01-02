# Tests of CTMRG3D without a cluster expansion: the rotations of the 27 tensors, PEPOs with an exact solution, and the class projectors.
# Every test prints its numbers.
using TensorKit
using MPSKit
using ClusterExpansions
using LinearAlgebra
using Random
using Test
include(joinpath(@__DIR__, "pepos.jl"))

Random.seed!(20261105)

# Expectation value of a one-site operator after a FIXED number of CTMRG iterations. The stopping rule of MPSKit.leading_boundary(::CTMRG3D) looks only at the corner spectrum of C[1];
# for rank-one corners (decoupled directions) it stops after miniter + 1 iterations while the faces A are still far from converged, so the number of iterations is fixed here.
function ctmrg3d_value(PEPO, obs, χp, χe; iterations, west_updates = :auto)
    O, M = O_and_M(PEPO, obs)
    env = CE.CTMRG3D(O; trunc_env = truncrank(χe), trunc_bpeps = truncrank(χp), Vbp = ℂ^χp, Vv = ℂ^χe, miniter = iterations, maxiter = iterations, tol = 0.0, west_updates)
    for _ in 1:iterations
        CE.ctmrgstep(env)
    end
    return CE.contract_onesite(env, M) / CE.contract_onesite(env, O)
end

@testset "rotations of the 27 tensors" begin
    Vp, Vbp, Vv = ℂ^2, ℂ^2, ℂ^3
    T = ComplexF64
    O = randn(T, one(Vp) ← Vp^6)
    env = CE.CTMRG3D(O; Vp, Vbp, Vv)
    for i in 1:6;  env.A[i] = randn(T, space(env.A[1])); end
    for i in 1:12; env.E[i] = randn(T, space(env.E[1])); end
    for i in 1:8;  env.C[i] = randn(T, space(env.C[1])); end
    M = randn(T, one(Vp) ← Vp^6)
    perms = Dict(:ud => (1, 6, 2, 4, 3, 5), :ns => (6, 2, 1, 3, 5, 4), :we => (5, 1, 3, 2, 4, 6))      # the permutations of env.O in rot_*_90
    rots = Dict(:ud => CE.rot_ud_90, :ns => CE.rot_ns_90, :we => CE.rot_we_90)
    val0 = CE.contract_onesite(env, M)
    relerr(a, b) = abs(a - b) / max(abs(a), abs(b))

    for k in (:ud, :ns, :we)
        e = deepcopy(env)
        for _ in 1:4; rots[k](e); end
        @test all(norm(x - y) == 0 for (X, Y) in ((e.C, env.C), (e.E, env.E), (e.A, env.A)) for (x, y) in zip(X, Y))      # fourth power = identity
        @test norm(e.O - env.O) == 0

        e = deepcopy(env); rots[k](e)
        @test relerr(CE.contract_onesite(e, permute(M, ((), perms[k]))), val0) < 1e-12          # invariance of the closed network
        @test relerr(CE.contract_onesite(e, M), val0) > 1e-6                                    # negative control: without permuting M the value does change
    end
    # random sequences of rotations
    for _ in 1:4
        e = deepcopy(env); Mr = M
        for _ in 1:rand(3:6)
            k = rand((:ud, :ns, :we)); rots[k](e); Mr = permute(Mr, ((), perms[k]))
        end
        @test relerr(CE.contract_onesite(e, Mr), val0) < 1e-12
    end
end

@testset "product state: <σˣ> = tanh(βh)" begin
    β, h = 0.2, 2.0
    ρ = exp(β * h * [0.0 1.0; 1.0 0.0])
    O = TensorMap(reshape(ρ, 2, 2, 1, 1, 1, 1, 1, 1), ℂ^2 ⊗ (ℂ^2)', ℂ^1 ⊗ ℂ^1 ⊗ ℂ^1 ⊗ (ℂ^1)' ⊗ (ℂ^1)' ⊗ (ℂ^1)')
    sx = TensorMap([0.0 1.0; 1.0 0.0], ℂ^2 ← ℂ^2)
    m = only(MPSKit.expectation_value(O, [sx], ℂ^1, ℂ^1; miniter = 3, maxiter = 30, tol = 1.0e-10))
    @test m ≈ tanh(β * h) atol = 1.0e-12
end

@testset "classical Ising chain along z (exact, bond dimension 2)" begin
    for (K, h) in ((0.5, 0.3), (1.0, 0.1))
        exact = sinh(h) / sqrt(sinh(h)^2 + exp(-4K))
        m = ctmrg3d_value(ising_pepo(K, 0.0, 0.0, h), sz, 2, 4; iterations = 160)
        @test real(m) ≈ exact atol = 1.0e-10
    end
end

@testset "classical 2D Ising model in the three planes (Onsager, K = 0.6)" begin
    K = 0.6
    onsager = (1 - sinh(2K)^-4)^(1 / 8)
    ms = Float64[]
    for Ks in ((0.0, K, K), (K, 0.0, K), (K, K, 0.0))             # (z, y, x) couplings: the N-E, U-E and U-N plane
        push!(ms, abs(real(ctmrg3d_value(ising_pepo(Ks..., 0.0), sz, 3, 3; iterations = 60))))
    end
    # the three orientations are the same physical problem
    @test maximum(ms) - minimum(ms) < 1.0e-8
    # Error of the environment with the U*sqrt(S) projectors (get_projectors_corner/_edge): 1.5e-3 at chi = 3, 4, 5, independent of chi, while a plain isometry corner transfer matrix reaches 1e-9 at chi = 3.
    # This is a measurement of the present state, NOT a statement that this is the right value: with U*S^p this plane test is exact only for p = 0, while the genuine 3D PEPO of test/contraction/bpeps.jl needs p >= 0.85.
    # If you change the projectors, the @test_broken below will report 'unexpectedly passed' and should be turned into a @test.
    @test abs(ms[1] - onsager) < 3.0e-3
    @test_broken abs(ms[1] - onsager) < 1.0e-6
end

@testset "class projectors without truncation: :svd = :oblique" begin
    # with matched bases every update is exact, so both kinds give the same value after the updates of the WEST, SOUTH and DOWN side
    for T in (Float64, ComplexF64)
        Random.seed!(7)
        V = ℂ^2
        O, M = O_and_M(randn(T, V ⊗ V' ← V ⊗ V ⊗ V ⊗ V' ⊗ V' ⊗ V'), TensorMap(T[1 0; 0 -1], V ← V))
        ms = map((:svd, :oblique)) do projectors
            env = CE.CTMRG3D(O; trunc_env = trunctol(; rtol = 1.0e-12), trunc_bpeps = trunctol(; rtol = 1.0e-12), Vbp = V, Vv = V, init = :random, projectors, projector_exponent = 0.0,
                             class_projectors = true)
            values = [onesite_value(env, O, M)]
            CE.partial_ctmrgstep(env)
            push!(values, onesite_value(env, O, M))
            for rotate in (CE.rot_ud_90, CE.rot_ns_90)
                rotate(env)
                CE.partial_ctmrgstep(env)
                foreach(_ -> rotate(env), 1:3)
                push!(values, onesite_value(env, O, M))
            end
            values
        end
        println("class projectors, $T: svd $(ms[1])\n", " "^(18 + length("$T")), "oblique $(ms[2])")
        @test all(isapprox(x, y; rtol = 1.0e-8) for (x, y) in zip(ms...))
    end
end

@testset "class projectors on a real PEPO with cube symmetry: the same fixed point as without (P = 1/2)" begin
    PEPO = ising_pepo(0.25, 0.25, 0.25, 0.0)
    m, mclass = [abs(only(MPSKit.expectation_value(PEPO, [sz], ℂ^3, ℂ^6; class_projectors, maxiter = 300, tol = 1.0e-8, ram_gib = RAM_GIB))) for class_projectors in (false, true)]
    println("β = 0.25, (6,3): without class $(round(m; digits = 8)), with class $(round(mclass; digits = 8))")
    @test m ≈ mclass atol = 1.0e-3
end
