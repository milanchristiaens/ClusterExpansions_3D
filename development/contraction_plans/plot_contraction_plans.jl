# All figures of the contraction plans: the benchmark of the plans (benchmark_contract_onesite.jl) and the memory of the sliced contraction (slicing_cost.jl).
# Nothing is timed here, and times of different machines are not mixed.

ENV["GKSwstype"] = "nul"     # no plot window: the plots are only saved to a file
using Plots, Printf
using Plots.PlotMeasures # for `mm`, used for plot margins
include(joinpath(@__DIR__, "..", "tools", "save_figure.jl"))
include(joinpath(@__DIR__, "tools", "bench_results.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
# the benchmark
const BENCH_MACHINE = "hortense"    # the results file of this machine ("hortense" or "laptop")
const BENCH_RAM = 5                 # GiB, only the plans for this RAM budget (5: the CTMRG3D runs)
const BENCH_CORES = 4               # only the times on this number of cores (except in the cores figure)
const BENCH_ALLOCATOR = "reuse"     # the allocator of the plans in the times figure (reuse: the default of contract_onesite_auto)
const FONTS = (; guidefontsize = 13, tickfontsize = 12, legendfontsize = 11, titlefontsize = 13)
# the memory of the sliced contraction
const SLICING_TREE = "current"      # the results file of this tree, for the budget BENCH_RAM
const GC_COLORS = Dict(1 => :royalblue, 10 => :darkorange)    # colour of a gc_every (any other value gets gray)
const RULE = (baseline = 1.4, factor = 2.7)                   # the memory rule of ONESITE_RAM_RULES (reuse): rss = baseline + factor × model peak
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

# ======================================================================================================================
# The plots
# ======================================================================================================================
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

# Left panel: the time of every plan; x = the dimension sets (sorted by mean time), y = time in seconds (log), one colour per tree.
# Right panel: the same points, but y = (time - mean of the set) / mean of the set in percent. The mean of a set is that of the median times of its plans.
function plot_bench(rows; deviation)
    order = dims_order(rows)
    n = length(order)
    xpos = Dict(d => i for (i, d) in enumerate(order))
    common = (; xlabel = "(χenv, χpeps, D), sorted by mean time", xticks = (1:n, dims_label.(order)), xlims = (0.5, n + 0.5), gridalpha = 0.25, FONTS...)
    if deviation
        p = plot(; ylabel = "deviation from the mean time [%]", legend = false, title = "deviation from the mean of the set", common...)
        hline!(p, [0.0]; color = :black, linewidth = 1, label = "")
    else
        ylims, yticks = log_time_axis(rows)
        p = plot(; ylabel = "time of the contraction [s]", yscale = :log10, ylims, yticks, legend = :topleft, title = "time per plan", minorgrid = true, minorgridalpha = 0.12, common...)
    end
    means = Dict(d => (v = [median_of(r.times) for r in rows if bench_dims(r) == d]; sum(v) / length(v)) for d in order)
    for (k, tk) in enumerate(TREE_KINDS)
        pts = [r for r in rows if tree_kind(r.source) == tk.kind]
        isempty(pts) && continue
        for r in pts
            m = means[bench_dims(r)]
            repeat_points!(p, xpos[bench_dims(r)] + dodge(k), deviation ? 100 .* (r.times .- m) ./ m : r.times, tk)
        end
        legend_point!(p, tk)
    end
    return p
end

# ONE figure with the two panels next to each other
function make_times_figure(rows)
    isempty(rows) && return nothing
    return panel_figure([plot_bench(rows; deviation = false), plot_bench(rows; deviation = true)]; layout = (1, 2), size = (1700, 640), left_margin = 10mm, bottom_margin = 10mm, top_margin = 4mm,
        plot_title = bench_label(), plot_titlefontsize = 12)
end

# ======================================================================================================================
# Reuse against manual allocator
# ======================================================================================================================
# The finished rows of one allocator
rows_of(rows, alloc) = [r for r in rows if r.alloc == alloc && isfinite(r.tmin)]

# The reuse row and the manual row of the same plan: same dimensions, same source (tree), same cuts and same RAM budget.
# (Not the name: SOURCE#N is counted per allocator, so a plan that only one allocator has would shift the numbers.)
plan_id(r) = (bench_dims(r), r.source, r.cuts, r.ram_gib)
function allocator_pairs(rows)
    man = Dict(plan_id(r) => r for r in rows_of(rows, "manual"))
    return [(a = r, b = man[plan_id(r)]) for r in rows_of(rows, "reuse") if haskey(man, plan_id(r))]
end

# Two times of the same plan: a (filled) and b (open marker), with the names na and nb. Left the times, right (b - a) / a in percent.
# The two times of one repeat come from the same job, so the right panel compares them repeat by repeat.
# x = the dimension sets, sorted by the mean time of a. nothing if no plan has both times.
function make_pair_figure(pairs, na, nb)
    isempty(pairs) && return nothing
    order = dims_order([p.a for p in pairs])
    n = length(order)
    xpos = Dict(d => i for (i, d) in enumerate(order))
    ylims, yticks = log_time_axis(vcat([p.a for p in pairs], [p.b for p in pairs]))
    common = (; xticks = (1:n, dims_label.(order)), xlims = (0.5, n + 0.5), gridalpha = 0.25, xlabel = "(χenv, χpeps, D), sorted by mean time", FONTS...)
    pt = plot(; ylabel = "time of the contraction [s]", yscale = :log10, ylims, yticks, legend = :topleft, minorgrid = true, minorgridalpha = 0.12,
        title = "filled = $na, open = $nb", common...)
    pr = plot(; ylabel = "(t_$nb - t_$na) / t_$na [%]", legend = false, title = "> 0: $nb is slower", common...)
    hline!(pr, [0.0]; color = :black, linewidth = 1, label = "")
    for (k, tk) in enumerate(TREE_KINDS)
        ps = [p for p in pairs if tree_kind(p.a.source) == tk.kind]
        isempty(ps) && continue
        for (; a, b) in ps
            x = xpos[bench_dims(a)] + dodge(k)
            repeat_points!(pt, x - 0.025, a.times, tk; width = 0.02)
            repeat_points!(pt, x + 0.025, b.times, tk; open = true, width = 0.02)
            both = intersect(a.repeats, b.repeats)
            t(r, i) = r.times[findfirst(==(i), r.repeats)]
            repeat_points!(pr, x, [100 * (t(b, i) - t(a, i)) / t(a, i) for i in both], tk)
        end
        legend_point!(pt, tk)
    end
    return panel_figure([pt, pr]; layout = (1, 2), size = (1700, 640), left_margin = 10mm, bottom_margin = 10mm, top_margin = 4mm,
        plot_title = bench_label(", $na against $nb: the same plan"), plot_titlefontsize = 12)
end

# Mock against real environment (reuse allocator)
function env_pairs(rows)
    ok = rows_of(rows, "reuse")
    real = Dict(plan_id(r) => r for r in ok if startswith(r.env, "real"))
    return [(a = r, b = real[plan_id(r)]) for r in ok if startswith(r.env, "mock") && haskey(real, plan_id(r))]
end

# The current tree on different numbers of cores: left the time with the line of a perfect speedup, right the core hours
function make_cores_figure(rows)
    isempty(rows) && return nothing
    cores = sort(unique(r.blas for r in rows))
    common = (; xlabel = "cores", xscale = :log2, xticks = (cores, string.(cores)), gridalpha = 0.25, FONTS...)
    ylims, yticks = log_time_axis(rows)
    pt = plot(; ylabel = "time of the contraction [s]", yscale = :log10, ylims, yticks, legend = :bottomleft, title = "time (dashed: perfect speedup)", common...)
    ph = plot(; ylabel = "core hours of the contraction", legend = :topleft, title = "cost", common...)
    for (i, d) in enumerate(sort(unique(bench_dims.(rows))))
        rr = sort([r for r in rows if bench_dims(r) == d]; by = r -> r.blas)
        c = [r.blas for r in rr]; t = [median_of(r.times) for r in rr]
        color = TREE_KINDS[i].color
        plot!(pt, c, t[1] * c[1] ./ c; color, linestyle = :dash, linewidth = 1, label = "")
        for (p, f) in ((pt, (c, t) -> t), (ph, (c, t) -> c * t / 3600))
            plot!(p, c, f.(c, t); color, linewidth = 2, label = "($(dims_label(d)))")
            scatter!(p, [r.blas for r in rr for _ in r.times], [f(r.blas, t) for r in rr for t in r.times]; color, marker = :circle, markersize = 5, markeralpha = 0.7, markerstrokewidth = 0, label = "")
        end
    end
    ylims!(ph, 0, 1.15 * maximum(r.blas * maximum(r.times) for r in rows) / 3600)
    return panel_figure([pt, ph]; layout = (1, 2), size = (1500, 600), left_margin = 10mm, bottom_margin = 10mm, top_margin = 4mm,
        plot_title = "contract_onesite, current tree, plans for $(BENCH_RAM) GiB (every point is one repetition, the line is the median)", plot_titlefontsize = 12)
end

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

# Makes one figure and saves it next to the results; makefig returns nothing when the data for it is missing
function save_bench_figure(makefig, script, name)
    fig = makefig()
    fig === nothing ? @info("$name not made: no data for it") : @info("Plot saved: $(save_figure(fig, bench_path(script, name * ".pdf")))")
    return nothing
end

function plot_benchmark()
    script = "benchmark_contract_onesite"
    path = bench_path(script, "results_$BENCH_MACHINE.csv")
    isfile(path) || return @warn "no file $path"
    rows = [r for r in read_bench_results(path) if r.ram_gib == BENCH_RAM && isfinite(r.tmin)]
    for_cores(r) = startswith(r.env, "mock seed $CORES_SEED ")
    pooled = pool_repetitions([r for r in rows if !for_cores(r) && r.blas == BENCH_CORES])
    mock = [r for r in pooled if startswith(r.env, "mock")]
    save_bench_figure(() -> make_times_figure(rows_of(mock, BENCH_ALLOCATOR)), script, "times_$BENCH_MACHINE")
    save_bench_figure(() -> make_pair_figure(allocator_pairs(mock), "reuse", "manual"), script, "allocators_$BENCH_MACHINE")
    save_bench_figure(() -> make_pair_figure(env_pairs(pooled), "mock", "real"), script, "mock_vs_real_$BENCH_MACHINE")
    save_bench_figure(() -> make_cores_figure([r for r in rows if for_cores(r)]), script, "cores_$BENCH_MACHINE")
    return nothing
end

# ======================================================================================================================
# The memory of the sliced contraction: for one tree the peak memory against the model peak.
# ======================================================================================================================
# One row per line of a results file (rows without a time, skipped or failed plans, are dropped)
function read_slicing(path)
    lines = filter(!isempty, readlines(path))
    names = split(lines[1], '\t')
    rows = NamedTuple[]
    for l in lines[2:end]
        v = Dict(zip(names, split(l, '\t'; limit = length(names))))
        t = parse(Float64, v["time_s"])
        isfinite(t) || continue
        push!(rows, (dims = (parse(Int, v["chi_env"]), parse(Int, v["chi_peps"]), parse(Int, v["D"])), k = parse(Int, v["k"]), kmin = parse(Int, v["k_min"]),
                     gc = parse(Int, v["gc_every"]), slices = parse(Float64, v["slices"]), flops = parse(Float64, v["flops"]), peak = parse(Float64, v["peak_gib"]),
                     time = t, rss = parse(Float64, v["rss_gib"])))
    end
    return rows
end

gc_color(g) = get(GC_COLORS, g, :gray)

# peak resident memory against the model peak, the memory rule and the least-squares line (gc_every = 1)
function memory_panel(rows, title)
    p = plot(; title, xlabel = "model peak (GiB)", ylabel = "peak resident memory of the run (GiB)", legend = :topleft, gridalpha = 0.25, size = (900, 600), margin = 6mm, FONTS...)
    for g in sort(unique(r.gc for r in rows))
        rr = [r for r in rows if r.gc == g]
        scatter!(p, [r.peak for r in rr], [r.rss for r in rr]; color = gc_color(g), markerstrokewidth = 0, markersize = 5, label = "gc_every $g")
    end
    xmax = maximum(r.peak for r in rows)
    plot!(p, [0, xmax], [RULE.baseline, RULE.baseline + RULE.factor * xmax]; color = :black, linestyle = :dash, label = "rule $(RULE.baseline) + $(RULE.factor) × peak")
    fit = [r for r in rows if r.gc == 1 && r.peak >= 0.05]
    if length(fit) >= 2
        β = hcat(ones(length(fit)), [r.peak for r in fit]) \ [r.rss for r in fit]
        plot!(p, [0, xmax], [β[1], β[1] + β[2] * xmax]; color = :royalblue, label = @sprintf("fit (gc 1): %.2f + %.2f × peak", β[1], β[2]))
    end
    return p
end

function plot_slicing()
    script = "slicing_cost"
    path = bench_path(script, "results_$(slicing_label(SLICING_TREE, BENCH_RAM)).tsv")
    isfile(path) || return @warn "no file $path"
    rows = read_slicing(path)
    save_bench_figure(() -> isempty(rows) ? nothing : memory_panel(rows, "memory of the sliced contraction, tree $SLICING_TREE"), script, "memory_$SLICING_TREE")
    return nothing
end

plot_benchmark()
plot_slicing()
