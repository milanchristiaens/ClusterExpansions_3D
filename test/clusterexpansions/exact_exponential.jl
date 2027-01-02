# The cluster expansion against the exact e^{-βH} on a small open piece of the lattice, for the transverse-field Ising model at g = 4.5, where the terms of H do not commute.
# The relative error of a PEPO with all clusters up to P sites must go as β^P: first the 2D PEPO for P = 2 and 3, then the 3D PEPO with P = 3 of our runs, also of the layered model.
# For P = 4 the piece is almost completely covered, so there we only ask for a very small error.
using TensorKit
using ClusterExpansions
using LinearAlgebra
using Random
using Test
const CE = ClusterExpansions

Random.seed!(1234)
const J, g = 1.0, 4.5
const βs = (0.05, 0.025)

# the order of the error, from its values at the two β
function check_order(name, errors, P)
    order = log(errors[1] / errors[2]) / log(βs[1] / βs[2])
    println("$name, P = $P: errors $(errors[1]) and $(errors[2]), order $order")
    @test order ≈ P atol = 0.1P
end

# e^{-βH} on a few sites (x, y, z) as a matrix, the first site is the fastest index; couplings along x, y and z
function exact_exponential(sites, couplings, field, β)
    σz, σx = [1.0 0.0; 0.0 -1.0], [0.0 1.0; 1.0 0.0]
    on(ops...) = foldl((A, k) -> kron(get(Dict(ops...), k, Matrix(1.0I, 2, 2)), A), eachindex(sites); init = ones(1, 1))
    H = -field * sum(on(k => σx) for k in eachindex(sites))
    for i in eachindex(sites), j in eachindex(sites)
        d = findfirst(k -> sites[j] .- sites[i] == ntuple(==(k), 3), 1:3)
        d === nothing || (H -= couplings[d] * on(i => σz, j => σz))
    end
    return exp(-β * Symmetric(H))
end

@testset "2D, 2 x 3 sites" begin
    cluster = CE.Cluster([(x, y) for x in 0:1 for y in 0:2])
    function relative_error(symmetry, T, P, β)
        ce = ising_operators(J, g, 0.0; T, symmetry, p = P)
        PEPO = CE.clusterexpansion(T, P, β, ce.twosite_op, ce.onesite_op; spaces = ce.spaces, verbosity = 0, symmetry, svd = ce.svd)[1]
        # normal numbers are precise enough for the contraction
        PEPO = Dict(k => TensorMap(ComplexF64.(convert(Array, t)), space(t)) for (k, t) in PEPO)
        U = reshape(convert(Array, CE.contract_PEPO(ComplexF64, cluster, PEPO, ce.spaces)), 2^6, 2^6)
        exact = exact_exponential([(x, y, 0) for x in 0:1 for y in 0:2], (J, J, J), g * J, β)
        return norm(U - exact) / norm(exact)
    end
    for (symmetry, T) in ((nothing, BigFloat), ("C4v", Complex{BigFloat})), P in 2:3
        check_order("2D, symmetry $symmetry", relative_error.(Ref(symmetry), T, P, βs), P)
    end
    error = relative_error(nothing, BigFloat, 4, βs[1])
    println("2D, P = 4: error $error")
    @test error < 1.0e-6
end

# The PEPO on a cube of 2 x 2 x 2 open sites, as a matrix of 2⁸ x 2⁸. Every site has three bonds to the other sites, and the first (empty) level on its three outer legs
function cube_operator(PEPO)
    O = convert(Array, PEPO)                        # [out, in, UP, NORTH, EAST, DOWN, SOUTH, WEST]
    D = size(O, 3)
    # the legs of a site to the others, in the order z, y, x
    function site(z, y, x)
        legs = (z == 0 ? 3 : 6, y == 0 ? 4 : 7, x == 0 ? 5 : 8)
        o = O[ntuple(k -> k <= 2 || k in legs ? (:) : 1, 8)...]
        return reshape(permutedims(o, (1, 2, (2 .+ invperm(sortperm([legs...])))...)), 4, D, D, D)
    end
    # a layer of four sites: [the four physical pairs; the four vertical bonds]
    function layer(z)
        a, b, c, d = site(z, 0, 0), site(z, 0, 1), site(z, 1, 0), site(z, 1, 1)
        @tensor L[-1 -2 -3 -4; -5 -6 -7 -8] := a[-1 -5 1 2] * b[-2 -6 3 2] * c[-3 -7 1 4] * d[-4 -8 3 4]
        return reshape(L, 4^4, :)
    end
    pairs = reshape(layer(0) * transpose(layer(1)), ntuple(_ -> 2, 16))      # out and in of every site
    return reshape(permutedims(pairs, (1:2:15..., 2:2:16...)), 2^8, 2^8)
end

@testset "3D, 2 x 2 x 2 sites" begin
    models = ("cube symmetry" => (ising_operators(J, g, 0.0; T = BigFloat, symmetry = "Oh"), (J, J, J), g * J),
              "layered" => (ising_operators((J, J, 0.5J), 3.5), (J, J, 0.5J), 3.5))
    for (name, (ce, couplings, field)) in models
        errors = map(βs) do β
            exact = exact_exponential([(x, y, z) for z in 0:1 for y in 0:1 for x in 0:1], couplings, field, β)
            norm(cube_operator(evolution_operator_cubic(ce, β; T_conv = Float64)) - exact) / norm(exact)
        end
        check_order("3D, $name", errors, 3)
    end
end
