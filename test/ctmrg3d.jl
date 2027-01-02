# Tests of the 3D CTMRG methods (CTMRG3D, CTMRG3DOctant, CTMRG3DOctantGeneral) without a cluster expansion: the rotations of the 27 tensors, PEPOs with an exact solution, the class projectors,
# and the octants against CTMRG3D, against Monte Carlo and against each other. At the end one classical model as a complex PEPO, a real PEPO and a real PEPO without cube symmetry.
# Every test prints its numbers.
using TensorKit
using TensorKitTensors
using MPSKit
using ClusterExpansions
using LinearAlgebra
using Random
using Test
const CE = ClusterExpansions
const RAM_GIB = 5                   # memory of the sliced contractions of the cube

Random.seed!(20261105)

# the traced O and the M of an observable, as in expectation_value
function O_and_M(PEPO, obs)
    @tensor O[-1 -2 -3 -4 -5 -6] := twist(PEPO, 2)[1 1; -1 -2 -3 -4 -5 -6]
    @tensor M[-1 -2 -3 -4 -5 -6] := twist(PEPO, 2)[1 2; -1 -2 -3 -4 -5 -6] * obs[2; 1]
    return flip(permute(O, ((), (1, 2, 3, 4, 5, 6))), [4 5 6]), flip(permute(M, ((), (1, 2, 3, 4, 5, 6))), [4 5 6])
end
onesite_value(env, O, M) = CE.contract_onesite_dispatch(env, M, RAM_GIB) / CE.contract_onesite_dispatch(env, O, RAM_GIB)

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

# classical Ising PEPO O[s s'; u n e d s w] = δ_{s s'} e^{h s} Π B[s, a], B = sqrt([[e^K, e^-K], [e^-K, e^K]]), exact with bond dimension 2 in every direction (K = 0: rank-one, uncoupled bond).
# CTMRG3D needs the same virtual space on all six legs, so uncoupled directions also have dimension 2.
function bondmat(K)
    λ, V = eigen(Symmetric([exp(K) exp(-K); exp(-K) exp(K)]))
    return V * Diagonal(sqrt.(max.(λ, 0.0))) * V'
end
function ising_pepo(Kz, Ky, Kx, h)
    Bz, By, Bx = bondmat(Kz), bondmat(Ky), bondmat(Kx)
    arr = zeros(2, 2, 2, 2, 2, 2, 2, 2)
    for σ in 1:2, u in 1:2, n in 1:2, e in 1:2, d in 1:2, s in 1:2, w in 1:2
        arr[σ, σ, u, n, e, d, s, w] = exp(h * (σ == 1 ? 1.0 : -1.0)) * Bz[σ, u] * Bz[σ, d] * By[σ, n] * By[σ, s] * Bx[σ, e] * Bx[σ, w]
    end
    return TensorMap(arr, ℂ^2 ⊗ (ℂ^2)', ℂ^2 ⊗ ℂ^2 ⊗ ℂ^2 ⊗ (ℂ^2)' ⊗ (ℂ^2)' ⊗ (ℂ^2)')
end
sz = TensorMap(Float64[1 0; 0 -1], ℂ^2 ← ℂ^2)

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
    # This is a measurement of the present state, NOT a statement that this is the right value: with U*S^p this plane test is exact only for p = 0, while the genuine 3D PEPO of test/bpeps.jl needs p >= 0.85.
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

# ----------------------------------------------------------------------------------------------------------------------
# The octants. n steps from the BP start give a cube of (3 + 2n)³ sites with the BP messages on its outer legs
# ----------------------------------------------------------------------------------------------------------------------
function octant_steps(alg, O, χe, χp, n; kwargs...)
    env = alg(O; Vv = ℂ^χe, Vbp = ℂ^χp, eigensolver = :dense_eigen, kwargs...)
    for _ in 1:n
        CE.ctmrgstep(env)
    end
    return env
end
# the average of a tensor over the 48 rotations and reflections of the cube (permutations of the legs U, N, E, D, S, W)
function cube_average(o)
    group = Set([(1, 2, 3, 4, 5, 6)])
    while true
        new = union(group, [Tuple(g[h[i]] for i in 1:6) for g in group for h in ((2, 1, 3, 5, 4, 6), (3, 2, 1, 6, 5, 4), (4, 2, 3, 1, 5, 6))])
        length(new) == length(group) && break
        group = new
    end
    @assert length(group) == 48
    return sum(permutedims(o, g) for g in group) / 48
end

@testset "one step of the octants without truncation = six updates of CTMRG3D" begin
    Random.seed!(3)
    V6 = one(ℂ^2) ← (ℂ^2)^6
    # the bonds grow from 2 to χenv = 2⁴ and χpeps = 2², so nothing is cut
    for (alg, name, o) in ((CTMRG3DOctant, "cube symmetry", cube_average(randn(2, 2, 2, 2, 2, 2))), (CTMRG3DOctantGeneral, "no symmetry", randn(2, 2, 2, 2, 2, 2)))
        O, M = TensorMap(o, V6), randn(Float64, V6)
        start, oct = [octant_steps(alg, O, 16, 4, n; init = :nishino_okunishi, init_seed = 5) for n in (0, 1)]
        env = CE.CTMRG3D(O; trunc_env = notrunc(), trunc_bpeps = notrunc(), Vv = ℂ^2, Vbp = ℂ^2, projectors = :svd, projector_exponent = 0.0, class_projectors = true, west_updates = 1,
                         env0 = CE.expand_to_ctmrg3d(start))
        CE.ctmrgstep(env)
        m, mfull = onesite_value(oct, O, M), onesite_value(env, O, M)
        println("$name: octant $(round(m; digits = 10)), CTMRG3D $(round(mfull; digits = 10))")
        @test m ≈ mfull rtol = 1.0e-6
        if alg === CTMRG3DOctant
            (; c, e, a) = oct
            @test norm(permutedims(c, (2, 3, 1)) - c) < 1.0e-10
            @test norm(permutedims(e, (2, 1, 3, 4)) - e) < 1.0e-10
            @test norm(permutedims(a, (1, 3, 4, 5, 2)) - a) < 1.0e-10
        end
    end
end

@testset "two and three steps: the cube of 7³ and 9³ Ising spins against Monte Carlo" begin
    O, M = O_and_M(ising_pepo(0.23, 0.23, 0.23, 0.0), sz)
    for (n, mc) in ((2, 0.58916), (3, 0.57510))        # Monte Carlo, error 5e-5
        ms = [abs(onesite_value(octant_steps(alg, O, 8, 3, n), O, M)) for alg in (CTMRG3DOctant, CTMRG3DOctantGeneral)]
        println("$(3 + 2n)³ spins, β = 0.23, (8,3): CTMRG3DOctant $(round(ms[1]; digits = 6)), CTMRG3DOctantGeneral $(round(ms[2]; digits = 6)), Monte Carlo $mc")
        @test all(m -> isapprox(m, mc; atol = 1.0e-3), ms)
    end
end

@testset "CTMRG3DOctant = CTMRG3DOctantGeneral for a PEPO with cube symmetry" begin
    O, M = O_and_M(ising_pepo(0.23, 0.23, 0.23, 0.0), sz)
    for face_projector in (:lead_weighted, :unweighted), n in (2, 3)
        m, mgeneral = [abs(onesite_value(octant_steps(alg, O, 6, 3, n; face_projector), O, M)) for alg in (CTMRG3DOctant, CTMRG3DOctantGeneral)]
        println("$face_projector, $n steps, (6,3): $(round(m; digits = 10)) and $(round(mgeneral; digits = 10))")
        @test m ≈ mgeneral atol = 1.0e-8
    end
end

@testset "CTMRG3DOctantGeneral without any symmetry: rotations and mirror images of the lattice" begin
    Random.seed!(11)
    O, M = O_and_M(ising_pepo(0.22, 0.16, 0.10, 0.3), sz)
    # G on one end of every bond and its inverse on the other end: the same model, but O loses its mirror planes
    Gs = [I + 0.3 * randn(2, 2) for _ in 1:3]
    function change_bonds(X)
        x = convert(Array, X)
        for (k, G) in enumerate((Gs..., inv.(transpose.(Gs))...))
            perm = (k, (j for j in 1:6 if j != k)...)
            x = permutedims(reshape(transpose(G) * reshape(permutedims(x, perm), 2, :), 2, 2, 2, 2, 2, 2), invperm(perm))
        end
        return x
    end
    o, m = change_bonds(O), change_bonds(M)
    value(perm) = (Op = TensorMap(permutedims(o, perm), space(O)); Mp = TensorMap(permutedims(m, perm), space(M)); onesite_value(octant_steps(CTMRG3DOctantGeneral, Op, 6, 3, 3), Op, Mp))
    m0 = value((1, 2, 3, 4, 5, 6))
    println("without symmetry, (6,3), 3 steps: $m0")
    for (name, perm) in ("rotation over 90°" => (1, 3, 5, 4, 6, 2), "rotation over 120°" => (2, 3, 1, 5, 6, 4), "mirror image UP-DOWN" => (4, 2, 3, 1, 5, 6), "inversion" => (4, 5, 6, 1, 2, 3))
        mp = value(perm)
        println("   $name: $mp")
        @test mp ≈ m0 atol = 1.0e-7
    end
end

# ----------------------------------------------------------------------------------------------------------------------
# The versions of a PEPO
# ----------------------------------------------------------------------------------------------------------------------
# A classical model with two spins σ, τ on every site, the weight 1 + a σσ' + b στσ'τ' on a bond and the fields h on σ and hτ on τ. We write the bond as Q·Qᵀ with the columns 1, σ and στ.
# For b < 0 the last column is imaginary: a complex PEPO with cube symmetry. For hτ = 0 the traced O has only even powers of this column, so then the real part of the PEPO is enough. The last version
# has a real column with opposite signs on the two ends of a bond, so it is real but without the mirror planes.
function two_spin_pepo(version; a = 0.18, b = -0.12, h = 0.1, hτ = 0.0)
    spins = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    column(z) = [(1.0, sqrt(a) * σ, sqrt(-b) * z * σ * τ)[k] for (σ, τ) in spins, k in 1:3]
    Qs = version === :nosym ? (column(1), column(-1)) : (column(1im), column(1im))
    arr = zeros(ComplexF64, 4, 4, 3, 3, 3, 3, 3, 3)
    for i in CartesianIndices((3, 3, 3, 3, 3, 3)), p in 1:4
        arr[p, p, i] = exp(h * spins[p][1] + hτ * spins[p][2]) * prod(Qs[k <= 3 ? 1 : 2][p, i[k]] for k in 1:6)
    end
    V, P = ℂ^3, ℂ^4
    return TensorMap(version === :complex ? arr : real(arr), P ⊗ P' ← V ⊗ V ⊗ V ⊗ V' ⊗ V' ⊗ V')
end

@testset "complex PEPO = its real part = the real PEPO without cube symmetry" begin
    σ = TensorMap(diagm([1.0, 1.0, -1.0, -1.0]), ℂ^4 ← ℂ^4)
    ctmrg(PEPO; kwargs...) = only(MPSKit.expectation_value(PEPO, [σ], ℂ^3, ℂ^6; init = :bp_first, maxiter = 200, tol = 1.0e-9, ram_gib = RAM_GIB, kwargs...))
    algorithms = ["svd with class projectors" => PEPO -> ctmrg(PEPO; class_projectors = true),
                  "CTMRG3DOctant" => PEPO -> ctmrg(PEPO; ctm_alg = CTMRG3DOctant),
                  "CTMRG3DOctantGeneral" => PEPO -> ctmrg(PEPO; ctm_alg = CTMRG3DOctantGeneral)]
    for hτ in (0.0, 0.3)        # with a field on τ the traced O is complex and there is no real part
        PEPOs = [v => two_spin_pepo(v; hτ) for v in (hτ == 0 ? (:complex, :real, :nosym) : (:complex, :nosym))]
        for (name, value) in algorithms
            # CTMRG3DOctant needs the cube symmetry
            ms = [v => value(PEPO) for (v, PEPO) in PEPOs if !(name == "CTMRG3DOctant" && v === :nosym)]
            println("hτ = $hτ, $name: ", join(("$v $m" for (v, m) in ms), ", "))
            @test all(x -> isapprox(last(x), last(ms[1]); atol = 1.0e-6), ms)
            @test abs(imag(last(ms[1]))) < 1.0e-8
        end
    end
end
