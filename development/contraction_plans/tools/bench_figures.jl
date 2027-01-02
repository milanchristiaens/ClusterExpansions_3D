# What the figures of the contraction plans and of their checks have in common: the colours and markers of the trees, the time axis and the points of the repeats.
# Nothing is timed here, and times of different machines are not mixed.

ENV["GKSwstype"] = "nul"     # no plot window: the plots are only saved to a file
using Plots, Printf
using Plots.PlotMeasures # for `mm`, used for plot margins
include(joinpath(@__DIR__, "..", "..", "tools", "save_figure.jl"))
include(joinpath(@__DIR__, "bench_results.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
const BENCH_MACHINE = "hortense"    # the results file of this machine ("hortense" or "laptop")
const BENCH_RAM = 5                 # GiB, only the plans for this RAM budget (5: the CTMRG3D runs)
const BENCH_CORES = 4               # only the times on this number of cores
const FONTS = (; guidefontsize = 13, tickfontsize = 12, legendfontsize = 11, titlefontsize = 13)
# ======================================================================================================================

# ======================================================================================================================
# Helpers for the plots
# ======================================================================================================================
# The four kinds of trees, always in this order with this colour and marker (the colour follows the tree, never its rank).
# Markers differ too, so that the plots can also be read without colour (a 5th kind needs a marker and colour here)
const TREE_KINDS = [
    (; kind = "opt-true", color = "#eb6834", marker = :utriangle),
    (; kind = "ome-flops", color = "#1baf7a", marker = :diamond),
    (; kind = "current", color = "#2a78d6", marker = :circle),
    (; kind = "ome-sc", color = "#eda100", marker = :square),
    (; kind = "ome-flops-mincuts", color = "#7b3fbf", marker = :star5),
    (; kind = "ome-sc-mincuts", color = "#a0522d", marker = :hexagon),
]

median_of(v) = (w = sort(v); n = length(w); (w[(n + 1) ÷ 2] + w[n ÷ 2 + 1]) / 2)
bench_dims(r) = (r.chi_env, r.chi_peps, r.D)
dims_label(d) = "$(d[1]),$(d[2]),$(d[3])"

# The dimension sets that have at least one finite time, sorted by the mean of the median times of their plans (so the slowest set is at the right of the plots)
function dims_order(rows)
    ok = filter(r -> isfinite(r.tmin), rows)
    dims = unique(bench_dims(r) for r in ok)
    meantime(d) = (v = [median_of(r.times) for r in ok if bench_dims(r) == d]; sum(v) / length(v))
    return sort(dims; by = meantime)
end

# Small horizontal shift of the 4 kinds around the integer x position of a dimension set, so that the points of one set do not lie on top of each other
dodge(k) = (k - (length(TREE_KINDS) + 1) / 2) * 0.1

# The text above a figure: what is fixed in the runs
bench_label(extra = "") = "contract_onesite$extra, plans for $(BENCH_RAM) GiB on $(BENCH_CORES) cores (every point is one repeat, the line is the median)"

# One plan in a figure: a point per repeat and a short line at their median
function repeat_points!(p, x, ys, tk; open = false, width = 0.047)
    isempty(ys) && return p
    plot!(p, [x - width, x + width], fill(median_of(ys), 2); color = tk.color, linewidth = 2, label = "")
    return scatter!(p, fill(x, length(ys)), ys; color = open ? :white : tk.color, marker = tk.marker, markersize = 4, markeralpha = open ? 1 : 0.7,
        markerstrokecolor = tk.color, markerstrokewidth = open ? 1.5 : 0, label = "")
end
legend_point!(p, tk) = scatter!(p, [NaN], [NaN]; color = tk.color, marker = tk.marker, markersize = 6, markerstrokewidth = 0, label = tk.kind)

# Limits and tick positions of the log time axis: ticks at 1, 2, 3, 5, 7, 10, 20, ... seconds written as plain numbers (instead of 10^0.6)
function log_time_axis(rows)
    ts = reduce(vcat, [r.times for r in rows])
    lo, hi = minimum(ts) / 1.3, maximum(ts) * 1.3
    vals = Float64[]
    for e in floor(Int, log10(lo)):ceil(Int, log10(hi)), m in (1, 2, 3, 5, 7)
        v = m * 10.0^e
        lo <= v <= hi && push!(vals, v)
    end
    return (lo, hi), (vals, [v >= 1 ? string(round(Int, v)) : string(round(v; sigdigits = 2)) for v in vals])
end

# The finished rows of one allocator
rows_of(rows, alloc) = [r for r in rows if r.alloc == alloc && isfinite(r.tmin)]

# What identifies a plan: dimensions, source (tree), cuts and RAM budget. (Not the name: SOURCE#N is counted per allocator, so a plan that only one allocator has would shift the numbers.)
plan_id(r) = (bench_dims(r), r.source, r.cuts, r.ram_gib)

# The number of the repeat, from the environment of a row ("mock seed 3 Float64", "real Float64", "real Float64 repeat 3")
repeat_number(env) = (m = match(r"(?:seed|repeat) (\d+)", env); m === nothing ? 1 : parse(Int, m[1]))

# One row per plan, allocator and environment kind, with the times of all repeats (times) and the repeat they belong to (repeats)
function pool_repetitions(rows)
    groups = Dict{Any,Vector{NamedTuple}}()
    for r in rows
        isfinite(r.tmin) && push!(get!(groups, (plan_id(r), r.alloc, startswith(r.env, "mock") ? "mock" : "real"), NamedTuple[]), r)
    end
    out = NamedTuple[]
    for g in values(groups)
        push!(out, merge(first(g), (; times = reduce(vcat, [r.times for r in g]), repeats = reduce(vcat, [fill(repeat_number(r.env), length(r.times)) for r in g]), tmin = minimum(r.tmin for r in g))))
    end
    return out
end

# All rows with a time of a script, and the plans for BENCH_RAM on BENCH_CORES cores with their repeats together
function finished_rows(script)
    path = bench_path(script, "results_$BENCH_MACHINE.csv")
    isfile(path) || @warn "no file $path"
    return filter(r -> isfinite(r.tmin), read_bench_results(path))
end
pooled_rows(script) = pool_repetitions(filter(r -> r.ram_gib == BENCH_RAM && r.blas == BENCH_CORES, finished_rows(script)))

# Makes one figure and saves it next to the results; makefig returns nothing when the data for it is missing
function save_bench_figure(makefig, script, name)
    fig = makefig()
    fig === nothing ? @info("$name not made: no data for it") : @info("Plot saved: $(save_figure(fig, bench_path(script, name * ".pdf")))")
    return nothing
end
