# All tests, in three groups; CE_TEST_GROUP (one of the names below) runs only one of them, as the jobs on GitHub do.
# Every file also runs on its own.
using SafeTestsets

const GROUP = get(ENV, "CE_TEST_GROUP", "all")
GROUP in ("all", "clusterexpansions", "time_evolution", "contraction") || error("CE_TEST_GROUP = $GROUP: use clusterexpansions, time_evolution or contraction")

if GROUP in ("all", "clusterexpansions")
    # the 2D and 3D cluster expansion against the exact exponential on a small open piece: the error must go as β^P
    @time @safetestset "Order of the cluster expansion" begin
        include("clusterexpansions/exact_exponential.jl")
    end
    # the ring of four tensors on a square of four sites
    @time @safetestset "Loop solver" begin
        include("clusterexpansions/loop_solver.jl")
    end
end

if GROUP in ("all", "time_evolution")
    # BP(β) and its last cut: the Bethe lattice at g = 0, and the observables before and after the cut at g = 4.5
    @time @safetestset "Time evolution in 3D" begin
        include("time_evolution/time_evolution_3d.jl")
    end
end

if GROUP in ("all", "contraction")
    # BP on the exact Ising network gives the magnetization of the Bethe lattice
    @time @safetestset "Belief propagation" begin
        include("contraction/bp.jl")
    end
    # CTMRG3D: the rotations, exactly solvable PEPOs and the class projectors
    @time @safetestset "CTMRG3D" begin
        include("contraction/ctmrg3d.jl")
    end
    # the octants against CTMRG3D and Monte Carlo, and the complex and real versions of one PEPO
    @time @safetestset "Octants of CTMRG3D" begin
        include("contraction/octants.jl")
    end
    # the boundary PEPS: the gradient against finite differences, the optimization, the observable and the two starts
    @time @safetestset "Variational boundary PEPS" begin
        include("contraction/bpeps.jl")
    end
    # the sliced contraction of the cube: every plan gives the same value
    @time @safetestset "contract_onesite slicing" begin
        include("contraction/onesite_slicing.jl")
    end
end
