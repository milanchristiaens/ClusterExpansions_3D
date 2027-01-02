# Makes the PEPO files of the models of CE_MODELS (names separated by +): the PEPOs at all β of the model, their 2D tensors for the vbPEPS and, for the checks of the starts, random start states.
# A job may also pass CE_PEPO_TRUNCATION, CE_PEPO_DBETA (models.jl), CE_PEPO_BETAS (more β: a list, compare or near) and CE_PEPO_ONLY_BETAS = true (only those β and no random start states). A file that is made again keeps the β it had.
# With CE_PEPO_ONLY_BETAS we only make the β that the file does not have yet and add them, so jobs with other β (CE_BETAS_PART) can work on the same file at the same time.

using TensorKit, TensorKitTensors, MPSKit, PEPSKit, ClusterExpansions
using JLD2, LinearAlgebra, Random, TimerOutputs
include(joinpath(@__DIR__, "models.jl"))
include(joinpath(@__DIR__, "pepos.jl"))
include(joinpath(@__DIR__, "..", "tools", "runs", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "tools", "runs", "timing_io.jl"))

# the time of every β (build_pepos), next to the PEPO file
seconds_file(path) = replace(path, r"\.jld2$" => "_seconds.csv")
# its rows; those of an older file, made by one job, get the columns that it does not have
function old_seconds(path)
    lines = filter(!isempty, readlines(path))
    n = length(lines) - 1
    return map(lines[2:end]) do l
        p = split(l, ',')
        length(p) == 4 && append!(p, ["0.0", string(max(6, parse(Int, p[4])))])
        length(p) == 6 && push!(p, string(n))
        join(p, ",")
    end
end
# the largest relative change of O under the permutations of its six legs of the symmetry of the model (the cube, or a square layer and UP <-> DOWN, or only UP <-> DOWN)
function lattice_asymmetry(PEPO, m)
    x = convert(Array, PEPO)
    o = sum(x[p, p, :, :, :, :, :, :] for p in axes(x, 1))
    perms = [(1, 3, 2, 4, 6, 5), (4, 5, 6, 1, 2, 3), (4, 2, 3, 1, 5, 6), (1, 5, 3, 4, 2, 6)]
    is_triangular(m) && (perms = [(4, 2, 3, 1, 5, 6)])
    is_layered(m) || is_triangular(m) || append!(perms, [(2, 1, 3, 5, 4, 6), (3, 2, 1, 6, 5, 4)])
    return maximum(norm(permutedims(o, p) - o) / norm(o) for p in perms)
end

# The data of a PEPO file together with those of the other β that were in it already, sorted by β; the start states of the checks are a list per step and χpeps.
# What only one of the two has, such as the 2D tensors when the traced O of the other β is complex, we leave out, and also empty lists (the method local has no cut_s).
const PER_BETA = (:beta, :pepo3d, :pepo3d_nosym, :pepo3d_complex, :O, :M, :evolve_s, :cut_s)
is_in(β, betas) = any(b -> isapprox(b, β; atol = 1.0e-10), betas)
function merge_betas(data, old)
    keep = findall(β -> !is_in(β, data.beta), old["beta"])
    order = sortperm(vcat(old["beta"][keep], data.beta))
    merged(x, y) = vcat(x[keep], y)[order]
    value(k) = k in PER_BETA ? merged(old[String(k)], data[k]) : k === :psi_start ? [map(merged, x, y) for (x, y) in zip(old["psi_start"], data.psi_start)] : data[k]
    in_both(k) = haskey(old, String(k)) && !(k in PER_BETA && (isempty(data[k]) || isempty(old[String(k)])))
    return (; (k => value(k) for k in keys(data) if in_both(k))...)
end

function make_pepo_file(name)
    m, path = model_settings(name), pepo_file(name)
    only_betas = get(ENV, "CE_PEPO_ONLY_BETAS", "false") == "true"
    # the β of the model, those of CE_PEPO_BETAS and those already in the file
    in_file = isfile(path) ? JLD2.load(path, "beta") : Float64[]
    betas = vcat(only_betas ? Float64[] : pepo_betas(m), env_override("CE_PEPO_BETAS", s -> job_betas(m, s), Float64[]))
    # with only_betas we add the β that are not in the file, or whose times we do not know. The PEPOs of the method vbpeps depend on CE_DIMS, so there we make all of them again
    add = only_betas && pepo_truncation(m) != "vbpeps"
    if add
        timed = isfile(seconds_file(path)) ? [parse(Float64, first(split(l, ','))) for l in old_seconds(seconds_file(path))] : Float64[]
        missing_betas = filter(β -> !(is_in(β, in_file) && is_in(β, timed)), betas)
        if isempty(missing_betas)
            @info "$name: $path has all β of $betas"
            return nothing
        end
        betas = missing_betas
    end
    betas = sort(unique(round.(add ? betas : vcat(betas, in_file); digits = 8)))
    reset_timer!(ClusterExpansions.to)
    t0 = time()
    layer, evolve_s, cut_s, first_s = time_layers(m), Float64[], Float64[], Float64[]
    # the check compares the times of the methods: first a short evolution, so that they do not contain the compilation
    only_betas && build_pepos(m; truncation = pepo_truncation(m), betas = pepo_truncation(m) == "vbpeps" ? betas[1:1] : [4 * m.dbeta], layer)
    Os = TimerOutputs.timeit(() -> build_pepos(m; truncation = pepo_truncation(m), betas, layer, evolve_s, cut_s, first_s), ClusterExpansions.to, "PEPOs of all β")
    Os = map(transpose_symmetric_pepo, Os)
    asym = maximum(O -> lattice_asymmetry(O, m), Os)
    eltypes = unique(string(scalartype(O)) for O in Os)
    # a complex PEPO (bh_a, xy_h1.5): we save its real part (all we need for the traces), the real PEPO without cube symmetry and the complex PEPO itself.
    # When the traced O is complex (D_CE > 3) there is no real part, so also no 2D tensors for the vbPEPS
    # If a β has no real PEPO without cube symmetry, we save the file without them: only octantgeneral and check_ctmrg_real_complex need them
    nosym = (;)
    if any(O -> scalartype(O) <: Complex, Os)
        real_Os = map(nosym_pepo, Os)
        nosym = (; pepo3d_complex = map(pack_tensor, Os))
        any(isnothing, real_Os) ? (@warn "$name: no real PEPO without cube symmetry at β = $(betas[isnothing.(real_Os)])") : (nosym = (; nosym..., pepo3d_nosym = map(pack_tensor, real_Os)))
    end
    real_O = all(has_real_trace, Os)
    data = (; model = m.name, beta = betas, D_CE = m.D_CE, dbeta = m.dbeta, pepo = pepo_name(m), nosym..., evolve_s, cut_s)
    if real_O
        Os = map(real_part_pepo, Os)
        O2 = map(ClusterExpansions.bpeps_pepo_tensor, Os)
        M2 = [[pack_tensor(ClusterExpansions.bpeps_pepo_tensor(O, obs)) for obs in model_observables(m)] for O in Os]
        data = (; data..., pepo3d = map(pack_tensor, Os), O = map(pack_tensor, O2), M = M2)
    else
        @info "$name: the traced O is complex (imaginary part $(maximum(traced_imag, Os))), so only CTMRG3D and BP can use this PEPO"
    end
    chipeps = !real_O || only_betas && !(isfile(path) && haskey(JLD2.load(path), "chipeps")) ? Int[] : get(START_CHIPEPS, m.name, Int[])
    if !isempty(chipeps)
        starts = [bpeps_start_states(O, chipeps, psi0_seed(β, m.dbeta)) for (β, O) in zip(betas, O2)]
        psi_start = [[[starts[i][j][k] for i in eachindex(Os)] for k in eachindex(chipeps)] for j in eachindex(START_STEPS)]
        data = (; data..., psi_start, chipeps, start_steps = START_STEPS)
    end
    second(v, i) = isempty(v) ? 0.0 : v[i]
    cores = env_override("CE_CORES", s -> parse(Int, s), Threads.nthreads())
    header = "beta,evolve_s,cut_s,threads,first_s,cores,betas_job"
    lines = [join((β, second(evolve_s, i), second(cut_s, i), Threads.nthreads(), second(first_s, i), cores, length(betas)), ",") for (i, β) in enumerate(betas)]
    # one job at a time changes the file. First a temporary file and then a new name, so a job that reads the file never sees half of one
    mkpath(dirname(path))
    with_results_lock(path) do
        if add && isfile(path)
            data = merge_betas(data, JLD2.load(path))
            isfile(seconds_file(path)) && append!(lines, filter(l -> !is_in(parse(Float64, first(split(l, ','))), betas), old_seconds(seconds_file(path))))
        end
        tmp = replace(path, r"\.jld2$" => "_tmp.jld2")
        jldsave(tmp; data...)
        mv(tmp, path; force = true)
        write(seconds_file(path), join([header; sort(lines; by = l -> parse(Float64, first(split(l, ','))))], "\n") * "\n")
    end
    write_timer_csv(replace(path, r"\.jld2$" => "_timing.csv"), timer_rows(ClusterExpansions.to))
    @info "$name: $(length(Os)) PEPOs in $(round(time() - t0; digits = 1)) s, element type $(join(eltypes, ", ")), largest lattice asymmetry $asym, saved to $path"
    asym < 1.0e-10 || @warn "$name: O does not have the symmetry of its lattice ($asym)"
    return nothing
end

foreach(make_pepo_file, split(get(ENV, "CE_MODELS", join(sort(collect(keys(MODELS))), "+")), '+'))
