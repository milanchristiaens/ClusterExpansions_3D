# The solvers of the loop: the operator that is left on a square of four sites after all clusters of three sites is written as a ring of four tensors.
# Bond dimension 4 is not enough, and with 5 the second-order solver must find it exactly. With symmetry = "C4v" the four tensors are rotated copies of each other, and the solver is LBFGS.
using TensorKit
using ClusterExpansions
using LinearAlgebra
using Random
using Test
const CE = ClusterExpansions

@testset "loop solver" begin
    Random.seed!(1654843513)
    β, P = 0.1, 3
    ce = ising_operators(1.0, 4.5, 0.0; T = Complex{BigFloat}, p = P)
    PEPO = CE.clusterexpansion(ce.T, P, β, ce.twosite_op, ce.onesite_op; spaces = ce.spaces, verbosity = 0)[1]
    cluster = CE.Cluster([(0, 0), (0, 1), (1, 0), (1, 1)])
    left = CE.exponentiate_hamiltonian(ce.twosite_op, ce.onesite_op, cluster, β) - CE.contract_PEPO(ce.T, cluster, PEPO, ce.spaces)
    RHS = zeros(ComplexF64, codomain(left), domain(left))
    foreach((a, b) -> a[2] .= b[2], blocks(RHS), blocks(left))

    spaces(D) = i -> i == 0 ? ℂ^1 : ℂ^D
    fit(D; symmetry = nothing) = CE.solve_4_loop_optim(RHS, spaces(D), cluster.levels_sites; verbosity = 0, symmetry)
    errors = [last(fit(D)) for D in (4, 5)]
    As, error_c4v = fit(8; symmetry = "C4v")
    println("error of the loop: $(errors[1]) for D = 4, $(errors[2]) for D = 5, $error_c4v for D = 8 with C4v")
    @test 1.0e-3 < errors[1] < 0.02
    @test errors[2] < 1.0e-9
    @test error_c4v < 1.0e-3
    # the tensors themselves, not only the error that the solver gives
    PEPO5 = merge(Dict{Any, Any}(PEPO), Dict(zip(cluster.levels_sites, first(fit(5)))))
    small = Dict(k => TensorMap(ComplexF64.(convert(Array, t)), space(t)) for (k, t) in PEPO5)
    U = CE.contract_PEPO(ComplexF64, cluster, small, i -> i >= 0 ? ce.spaces(i) : ℂ^5)
    exact = ComplexF64.(convert(Array, CE.exponentiate_hamiltonian(ce.twosite_op, ce.onesite_op, cluster, β)))
    println("the square with the ring of D = 5: relative error $(norm(convert(Array, U) - exact) / norm(exact))")
    @test norm(convert(Array, U) - exact) < 1.0e-12 * norm(exact)
    # the four tensors in the order of the ring
    at(levels) = As[findfirst(==(levels), cluster.levels_sites)]
    NW, SW = at((0, -1, -1, 0)), at((-1, -1, 0, 0))
    @test norm(CE.rotl90_fermionic(NW) - SW) < 1.0e-12 * norm(SW)
end
