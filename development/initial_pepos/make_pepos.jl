# Makes the PEPO files of the models of CE_MODELS (names separated by +): the PEPOs at all β of the model, their 2D tensors for the vbPEPS and, for the checks of the starts, random start states.
# A job may also pass CE_PEPO_TRUNCATION (models.jl) and CE_PEPO_BETAS (more β). A file that is made again keeps the β it had.

using TensorKit, TensorKitTensors, MPSKit, PEPSKit, ClusterExpansions
using JLD2, LinearAlgebra, Random, TimerOutputs
include(joinpath(@__DIR__, "models.jl"))
include(joinpath(@__DIR__, "pepos.jl"))
include(joinpath(@__DIR__, "..", "tools", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "tools", "timing_io.jl"))

# the largest relative change of O under the permutations of its six legs of the symmetry of the model (the cube, or a square layer and UP <-> DOWN)
function lattice_asymmetry(PEPO, m)
    x = convert(Array, PEPO)
    o = sum(x[p, p, :, :, :, :, :, :] for p in axes(x, 1))
    perms = [(1, 3, 2, 4, 6, 5), (4, 5, 6, 1, 2, 3), (4, 2, 3, 1, 5, 6), (1, 5, 3, 4, 2, 6)]
    is_layered(m) || append!(perms, [(2, 1, 3, 5, 4, 6), (3, 2, 1, 6, 5, 4)])
    return maximum(norm(permutedims(o, p) - o) / norm(o) for p in perms)
end

function make_pepo_file(name)
    m, path = model_settings(name), pepo_file(name)
    # the β of the model, those of CE_PEPO_BETAS and those already in the file
    betas = vcat(pepo_betas(m), env_override("CE_PEPO_BETAS", parse_betas, Float64[]), isfile(path) ? JLD2.load(path, "beta") : Float64[])
    betas = sort(unique(round.(betas; digits = 8)))
    reset_timer!(ClusterExpansions.to)
    t0 = time()
    Os = TimerOutputs.timeit(() -> build_pepos(m; truncation = pepo_truncation(m), betas), ClusterExpansions.to, "PEPOs of all β")
    asym = maximum(O -> lattice_asymmetry(O, m), Os)
    eltypes = unique(string(scalartype(O)) for O in Os)
    # a complex PEPO (bh_a, xy_h1.5): we save its real part (all we need for the traces), the real PEPO without cube symmetry and the complex PEPO itself
    nosym = any(O -> scalartype(O) <: Complex, Os) ? (; pepo3d_nosym = [pack_tensor(nosym_pepo(O)) for O in Os], pepo3d_complex = map(pack_tensor, Os)) : (;)
    Os = map(real_part_pepo, Os)
    O2 = map(ClusterExpansions.bpeps_pepo_tensor, Os)
    M2 = [[pack_tensor(ClusterExpansions.bpeps_pepo_tensor(O, obs)) for obs in model_observables(m)] for O in Os]
    data = (; model = m.name, beta = betas, D_CE = m.D_CE, dbeta = m.dbeta, pepo = pepo_name(m), pepo3d = map(pack_tensor, Os), nosym..., O = map(pack_tensor, O2), M = M2)
    chipeps = get(START_CHIPEPS, m.name, Int[])
    if !isempty(chipeps)
        starts = [bpeps_start_states(O, chipeps, psi0_seed(β, m.dbeta)) for (β, O) in zip(betas, O2)]
        psi_start = [[[starts[i][j][k] for i in eachindex(Os)] for k in eachindex(chipeps)] for j in eachindex(START_STEPS)]
        data = (; data..., psi_start, chipeps, start_steps = START_STEPS)
    end
    # first a temporary file and then a new name, so a job that reads the file never sees half of one
    mkpath(dirname(path))
    tmp = replace(path, r"\.jld2$" => "_tmp.jld2")
    jldsave(tmp; data...)
    mv(tmp, path; force = true)
    write_timer_csv(replace(path, r"\.jld2$" => "_timing.csv"), timer_rows(ClusterExpansions.to))
    @info "$name: $(length(Os)) PEPOs in $(round(time() - t0; digits = 1)) s, element type $(join(eltypes, ", ")), largest lattice asymmetry $asym, saved to $path"
    asym < 1.0e-10 || @warn "$name: O does not have the symmetry of its lattice ($asym)"
    return nothing
end

foreach(make_pepo_file, split(get(ENV, "CE_MODELS", join(sort(collect(keys(MODELS))), "+")), '+'))
