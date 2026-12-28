module ClusterExpansions

using MatrixAlgebraKit
using TensorKit, TensorKitTensors
using KrylovKit
using BlockTensorKit: ⊕, SumSpace
using MPSKit
using PEPSKit
using Graphs
using Zygote, OptimKit
using TensorOperations
using TensorOperations: ManualAllocator
using GenericLinearAlgebra, GenericSchur
import TimerOutputs     # TimerOutputs is imported WITHOUT its macros: the package defines its own `@timeit` below.
using TimerOutputs: TimerOutput


const to = TimerOutput()

# Largest allocation (in bytes, including sub-sections) of ONE call, per section name.
# Allocation = bytes allocated by the Julia GC; memory from malloc (ManualAllocator in contract_onesite) is not counted.
const MAXALLOC = Dict{String, Int}()
reset_max_alloc!() = empty!(MAXALLOC)
function record_max_alloc!(label, bytes)
    key = String(label)
    MAXALLOC[key] = max(get(MAXALLOC, key, 0), Int(bytes))
    return nothing
end

# Same use as TimerOutputs' `@timeit to "name" expr`: times the section with TimerOutputs
# and ALSO records the allocation of this single call in MAXALLOC (the largest one is kept).
macro timeit(to, label, ex)
    return quote
        b0 = TimerOutputs.gc_bytes()
        try
            TimerOutputs.@timeit($(esc(to)), $(esc(label)), $(esc(ex)))
        finally
            record_max_alloc!($(esc(label)), TimerOutputs.gc_bytes() - b0)
        end
    end
end

include("clusterexpansions/utility/symmetries.jl")

include("utility/observables.jl")
include("bpeps/bpeps_main.jl")
include("bpeps/bpeps_helpers.jl")
include("ctmrg3D/ctmrg3D_main.jl")
include("ctmrg3D/ctmrg3D_helpers.jl")
include("ctmrg3D/belief_propagation3D.jl")
include("ctmrg3D/ctmrg3D_octant.jl")
include("ctmrg3D/ctmrg3D_full.jl")
include("ctmrg3D/ctmrg3D_octant_general.jl")
include("utility/contract_onesite_slicing.jl")

include("time_evolution/local_truncation.jl")
include("time_evolution/local_truncation_cubic.jl")
include("time_evolution/bp_truncation.jl")
include("time_evolution/octant_truncation.jl")
include("time_evolution/final_truncation.jl")
include("time_evolution/final_truncation_general.jl")
include("time_evolution/boundary_truncation.jl")
include("time_evolution/simple_update_cubic.jl")

include("models/models.jl")
include("models/models_Trotter.jl")

include("time_evolution/time_evolve.jl")
include("time_evolution/time_evolve_cubic.jl")

include("clusterexpansions/generate_trees.jl")
include("clusterexpansions/generate_loops.jl")
include("clusterexpansions/clusters.jl")
include("clusterexpansions/contractions.jl")
include("clusterexpansions/PEPOs.jl")

include("clusterexpansions/solvers/linearsolvers.jl")
include("clusterexpansions/solvers/nonlinearsolvers_optimkit.jl")
include("clusterexpansions/solve_clusters.jl")

export rotl90_fermionic, rotl180_fermionic
export symmetrize

export PEPOObservable, PEPO_observables, localoperator_model, calculate_observables

export NoEnvTruncation

export approximate_state

export ClusterExpansion
export ising_operators
export spinless_fermion_operators, spinless_fermion_model
export heisenberg_operators
export tJ_operators
export bose_hubbard_operators

export TrotterDecomposition, ising_operators_Trotter

export evolution_operator
export StaticTimeEvolution, TimeDependentTimeEvolution
export UniformTimeEvolution
export UniformGroundStateTimeEvolution
export time_evolve

export evolution_operator_cubic, time_evolve_cubic
export CTMRG3D, CTMRG3DOctant, CTMRG3DOctantGeneral, boundary_free_energy, fold_scan
export bp_fixed_point, bp_expectation_value, bethe_ising_magnetization
export BPEnvTruncation, truncate_bp
export OctantEnvTruncation, truncate_octant
export FinalEnvTruncation, evolve_final, GeneralEnvTruncation, evolve_final_general
export truncate_boundary, boundary_density_matrix

export SUWeight3D, InfiniteWeightPEPS3D, InfinitePEPS3D, product_peps3D
export CubicHamiltonian, SimpleUpdate3D, simpleupdate3D, su_iter3D
export onesite_rdm, bond_rdm, energy_per_site, canonicalize3D

export DensityMatrixSpace, vectorize, unvectorize
export ThermalCubicHamiltonian, thermal_gate, infinite_temperature_peps3D
export cubic_pepo, cubic_pepo_purified

export clusterexpansion

end # module ClusterExpansions
