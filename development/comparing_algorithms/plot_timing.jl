# Where does the time go? One figure per model with all algorithms of the comparison: a bar of 100 % per algorithm, divided into the parts of its iterations.
# It reads the timing files of run_ctmrg.jl and run_vbpeps.jl (data/comparing_algorithms/<model>/timing) at the sets of the comparison figure, and is saved next to the results of the model.
# For the files of DETAILS we also make the five figures of make_timing_plots, for example for a PEPO file of make_pepos.jl.

ENV["GKSwstype"] = "nul"

using Plots, Printf, TimerOutputs
include(joinpath(@__DIR__, "..", "tools", "save_figure.jl"))
include(joinpath(@__DIR__, "..", "tools", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "tools", "timing_io.jl"))
include(joinpath(@__DIR__, "..", "tools", "timing_plots.jl"))
include(joinpath(@__DIR__, "..", "tools", "beta_figures.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
# model => (D_CE, pepo) as in the names of the timing files
const TIMING_PEPOS = ["tfim_g0" => (2, "exact"), "heis_af" => (4, "bp_beta_D10_dbeta0.02")]
# the algorithms, from left to right
const TIMING_CASES = [("svd_P05", "SVD"), ("obliqueclass", "Oblique"), ("octantleadweighted", "Octant"), ("octantgeneral", "Octant (general)"), ("vbpeps_bp", "VbPEPS")]
# the parts: (name, colour, sections of the timer). A section counts for the first part that names it, and its children belong to it unless they have their own part
const TIMING_PARTS = [
    ("observables", :gray60, ["contractions of O and the observables", "bPEPS: observable"]),
    ("enlarged tensors", :steelblue, ["enlarged_", "octant: B = C", "octant: M = B"]),
    ("projector of the corners", :firebrick, ["get_projectors_corner", "octant: P_c"]),
    ("projector of the faces", :darkorange, ["get_projectors_edge", "octant: P_f"]),
    ("projectors", :indianred, ["get_projectors_"]),
    ("new corners, edges and faces", :seagreen, ["renormalize_", "octant: new", "octant: enlarged E", "octant: Qᵀ"]),
    ("CTMRG of ⟨ψ|ψ⟩", :lightgreen, ["n2 leading_boundary"]),
    ("CTMRG of ⟨ψ|O|ψ⟩", :darkgreen, ["n3 leading_boundary"]),
    ("cost and gradient", :mediumpurple, ["forward pass", "backward pass"]),
    ("preconditioner", :hotpink, ["preconditioner"]),
    ("fresh environments (check)", :gold3, ["fresh cost"]),
]
const DETAILS = String[]                 # paths of timing files below data
# ======================================================================================================================

part_of(name) = findfirst(p -> any(s -> occursin(s, name), p[3]), TIMING_PARTS)

# The time of every part, and that of the rest, from the rows of a timer. We walk over the tree: the time of a section without its children goes to the part of the section itself or of the
# nearest section above it that has one
function part_times(rows)
    times = zeros(length(TIMING_PARTS) + 1)
    parts = Int[]                        # the part of every open section
    for r in rows
        resize!(parts, r.depth)
        push!(parts, something(part_of(r.name), r.depth == 0 ? length(times) : parts[end]))
        times[parts[end]] += r.self
    end
    return times
end

# the set of a case in the comparison figure, and its timing files (several when the β were divided over jobs)
function case_files(dir, model, D_CE, pepo, case)
    rows = filter(r -> (r.D_CE, r.pepo, r.case) == (D_CE, pepo, case) && isfinite(r.obs1), read_results("comparing_algorithms", model))
    isempty(rows) && return nothing
    set = case_dims(case, rows)
    name = "D$(D_CE)_$(pepo)_$(case)_$(set[1])_$(set[2])"
    files = filter(f -> f == "$name.csv" || startswith(f, name * "_part"), isdir(dir) ? readdir(dir) : String[])
    isempty(files) && println("$model: no timing file of $case at $set yet")
    return isempty(files) ? nothing : (set, joinpath.(dir, files))
end

function plot_model(model, D_CE, pepo)
    dir = model_data_dir("comparing_algorithms", model)
    bars = NamedTuple[]
    for (case, label) in TIMING_CASES
        x = case_files(joinpath(dir, "timing"), model, D_CE, pepo, case)
        x === nothing && continue
        set, files = x
        push!(bars, (; label = "$label\n($(set[1]),$(set[2]))", times = sum(f -> part_times(read_timer_csv(f)), files)))
    end
    isempty(bars) && (println("$model: no timing files of D_CE $D_CE, $pepo in $(joinpath(dir, "timing"))"); return nothing)
    parts = [[(p[1], p[2]) for p in TIMING_PARTS]; ("rest", :gray85)]
    plt = plot(; ylabel = "share of the time (%)", title = "$model, D_CE = $D_CE", xticks = (1:length(bars), [b.label for b in bars]), xlims = (0.4, length(bars) + 0.6), ylims = (0, 106),
               legend = :outerright, legendfontsize = 8, size = (350 + 130 * length(bars), 480), left_margin = 5mm, bottom_margin = 6mm, grid = :y)
    low = zeros(length(bars))
    for (k, (name, color)) in enumerate(parts)
        share = [100 * b.times[k] / sum(b.times) for b in bars]
        all(<(0.05), share) && continue
        for (i, s) in enumerate(share)
            plot!(plt, Plots.Shape([i - 0.35, i + 0.35, i + 0.35, i - 0.35], [low[i], low[i], low[i] + s, low[i] + s]); fillcolor = color, linecolor = :white, linewidth = 0.5, label = i == 1 ? name : "")
            s >= 6 && annotate!(plt, i, low[i] + s / 2, text("$(round(Int, s))%", 8, :black))
        end
        low .+= share
    end
    hours(s) = s < 360 ? "$(round(s / 60; sigdigits = 2)) min" : "$(round(s / 3600; sigdigits = 2)) h"
    foreach(((i, b),) -> annotate!(plt, i, 103, text(hours(sum(b.times)), 8, :black)), enumerate(bars))
    println("saved ", save_figure(plt, joinpath(dir, "timing_D$(D_CE)_$(pepo).png")))
    return nothing
end

function details(path)
    dir, file = splitdir(joinpath(DATA_DIR, path))
    name = replace(file, r"\.csv$" => "")
    under, under_name = occursin("vbpeps", name) ? ("bPEPS", "bpeps") : occursin("comparing_algorithms", path) ? ("leading_boundary", "ctmrg") : ("", "")
    make_timing_plots(read_timer_csv(joinpath(dir, file)), name, dir, name; under, under_name)
    return nothing
end

foreach(((model, (D_CE, pepo)),) -> plot_model(model, D_CE, pepo), TIMING_PEPOS)
foreach(details, DETAILS)
