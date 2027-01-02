# Tests of the octants of CTMRG3D (CTMRG3DOctant with cube symmetry, CTMRG3DOctantGeneral without): against CTMRG3D, against Monte Carlo and against each other.
# At the end one classical model as a complex PEPO, a real PEPO and a real PEPO without cube symmetry. Every test prints its numbers.
using TensorKit
using MPSKit
using ClusterExpansions
using LinearAlgebra
using Random
using Test
const PEPO_FILE = joinpath(@__DIR__, "pepos.jl")   # the same file as in ctmrg3d.jl
include(PEPO_FILE)

# n steps from the BP start give a cube of (3 + 2n)³ sites with the BP messages on its outer legs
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

@testset "the versions of the face projector: three steps against Monte Carlo" begin
    O, M = O_and_M(ising_pepo(0.23, 0.23, 0.23, 0.0), sz)
    for (face_projector, atol) in ((:lead_weighted, 1.0e-3), (:sigma_weighted, 1.0e-3), (:unweighted, 1.0e-3), (:full, 2.5e-3))
        m = abs(onesite_value(octant_steps(CTMRG3DOctant, O, 8, 5, 3; face_projector), O, M))
        println("$face_projector, 9³ spins, β = 0.23, (8,5): $(round(m; digits = 6)), Monte Carlo 0.57510")
        @test m ≈ 0.57510 atol = atol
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
