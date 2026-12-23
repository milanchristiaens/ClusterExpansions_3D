# Stage 1 of the BP comparison: evolves the CE PEPOs of the models of model_pepos.jl (transverse-field Ising at g ≠ 0, Bose-Hubbard) once to all their β
# and saves them in data/pepos/model_3D_<model>_*.jld2; we also check that every O is real and has the symmetry of its lattice (the cube for CTMRG3DOctant).
# For the models with vbpeps = true we also save the 2D tensors O, M (both observables) and the start states of the vbPEPS, as ising_model_3D_CE_pepos.jl.

using TensorKit
using TensorKitTensors
using MPSKit
using PEPSKit
using ClusterExpansions
using LinearAlgebra
using JLD2
using Random

include(joinpath(@__DIR__, "pepo_files.jl"))
include(joinpath(@__DIR__, "model_pepos.jl"))

# ======================================================================================================================
# Settings (a Hortense job may pass CE_MODELS: model names separated by +, since the names contain _)
# ======================================================================================================================
const RUN_MODELS = split(get(ENV, "CE_MODELS", "tfim_g2+tfim_g3.5+tfim_g4.5+bh_a+bh_b+heis_af+xxz_d2+xy_h1.5+tfim_layer"), '+')
const CHIPEPS = [3, 4, 5]          # χpeps of the vbPEPS start states
# ======================================================================================================================

# the largest relative change of O under the permutations of its six legs of the symmetry of the model (the cube, or a square layer and UP <-> DOWN)
function lattice_asymmetry(PEPO, m)
    @tensor O[-1 -2 -3 -4 -5 -6] := twist(PEPO, 2)[1 1; -1 -2 -3 -4 -5 -6]
    o = convert(Array, flip(permute(O, ((), (1, 2, 3, 4, 5, 6))), [4 5 6]))
    perms = [(1, 3, 2, 4, 6, 5), (4, 5, 6, 1, 2, 3), (4, 2, 3, 1, 5, 6), (1, 5, 3, 4, 2, 6)]
    is_layered(m) || append!(perms, [(2, 1, 3, 5, 4, 6), (3, 2, 1, 6, 5, 4)])
    return maximum(norm(permutedims(o, p) - o) / norm(o) for p in perms)
end

# the 2D tensors of the vbPEPS: O, M (a list of the two observables) and the start states psi_start[j][k][i] after START_STEPS[j] power steps
# for CHIPEPS[k] at β i
function bpeps_tensors(m, Os)
    obss = model_observables(m)
    O2 = [pack_tensor(ClusterExpansions.bpeps_pepo_tensor(O)) for O in Os]
    M2 = [[pack_tensor(ClusterExpansions.bpeps_pepo_tensor(O, obs)) for obs in obss] for O in Os]
    starts = [bpeps_start_states(ClusterExpansions.bpeps_pepo_tensor(O), CHIPEPS, psi0_seed(β, m.dbeta)) for (β, O) in zip(pepo_betas(m), Os)]
    psi_start = [[[starts[i][j][k] for i in eachindex(Os)] for k in eachindex(CHIPEPS)] for j in eachindex(START_STEPS)]
    return (; O = O2, M = M2, psi_start, chipeps = collect(Int, CHIPEPS), start_steps = START_STEPS)
end

function main()
    mkpath(MODEL_PEPO_DIR)
    for name in RUN_MODELS
        m = model_settings(name)
        t0 = time()
        Os = build_model_pepos(m; truncation = pepo_truncation(m))
        asym = maximum(O -> lattice_asymmetry(O, m), Os)
        eltypes = unique(string(scalartype(O)) for O in Os)
        path = model_pepo_file(name)
        tmp = replace(path, r"\.jld2$" => "_tmp.jld2")
        # a complex PEPO (bh_a, xy_h1.5): we save its real part (all we need for the traces) and the real PEPO without cube symmetry
        nosym = any(O -> scalartype(O) <: Complex, Os) ? (; pepo3d_nosym = [pack_tensor(nosym_pepo(O)) for O in Os]) : (;)
        Os = map(real_part_pepo, Os)
        data = (; model = name, beta = collect(Float64, pepo_betas(m)), D_CE = m.D_CE, dbeta = m.dbeta, pepo3d = [pack_tensor(O) for O in Os], nosym...)
        m.vbpeps && (data = (; data..., bpeps_tensors(m, Os)...))
        jldsave(tmp; data...)
        mv(tmp, path; force = true)
        @info "$name: $(length(Os)) PEPOs in $(round(time() - t0; digits = 1)) s, element type $(join(eltypes, ", ")), largest lattice asymmetry $asym, saved to $path"
        asym < 1e-10 || @warn "$name: O does not have the symmetry of its lattice ($asym)"
    end
    return nothing
end

main()
