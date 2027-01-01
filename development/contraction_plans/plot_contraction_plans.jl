# All figures of the contraction plans: the benchmark of the plans (benchmark_contract_onesite.jl) and the cost of slicing (slicing_cost.jl).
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
const BENCH_ALLOCATOR = "reuse"     # the allocator of the plans in the times figure (reuse: the default of contract_onesite_auto)
const BENCH_ENVIRONMENT = "mock"    # "mock" or "real": the environment of the plans in the times and allocators figures
# the cost of slicing
const SLICING_TREE = "current"      # the results files of this tree, one column of panels per RAM budget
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

bench_dims(r) = (r.chi_env, r.chi_peps, r.D)
dims_label(d) = "$(d[1]),$(d[2]),$(d[3])"

# The dimension sets that have at least one finite time, sorted by the mean time of their plans (fastest first, so the slowest set is at the right of the plots)
function dims_order(rows)
    ok = filter(r -> isfinite(r.tmin), rows)
    dims = unique(bench_dims(r) for r in ok)
    meantime(d) = (v = [r.tmin for r in ok if bench_dims(r) == d]; sum(v) / length(v))
    return sort(dims; by = meantime)
end

# Small horizontal shift of the 4 kinds around the integer x position of a dimension set, so that the points of one set do not lie on top of each other
dodge(k) = (k - (length(TREE_KINDS) + 1) / 2) * 0.1

# The text under the title: what is fixed in the run (taken from the rows, so it is also right when the plots are made again later)
function bench_label(rows)
    ok = filter(r -> isfinite(r.tmin), rows)
    isempty(ok) && return "no finished plan"
    uniq(f) = join(sort(unique(string(f(r)) for r in ok)), "/")
    return "contract_onesite (27 tensors, dense), environment: $(uniq(r -> r.env)), plans made for RAM budget $(uniq(r -> r.ram_gib)) GiB, allocator $(uniq(r -> r.alloc)), " *
           "BLAS threads $(uniq(r -> r.blas)), time = fastest repetition (see-through: the other repetitions)\n" *
           "varied: (χenv, χpeps, D) and tree + cut bonds        fixed: everything else"
end

# ======================================================================================================================
# The plots
# ======================================================================================================================
# Limits and tick positions of the log time axis: ticks at 1, 2, 3, 5, 7, 10, 20, ... seconds written as plain numbers (instead of 10^0.6)
function log_time_axis(rows)
    ts = [r.tmin for r in rows if isfinite(r.tmin)]
    lo, hi = minimum(ts) / 1.3, maximum(ts) * 1.3
    vals = Float64[]
    for e in floor(Int, log10(lo)):ceil(Int, log10(hi)), m in (1, 2, 3, 5, 7)
        v = m * 10.0^e
        lo <= v <= hi && push!(vals, v)
    end
    return (lo, hi), (vals, [v >= 1 ? string(round(Int, v)) : string(round(v; sigdigits = 2)) for v in vals])
end

# The times of the repetitions of a plan that are NOT the fastest one (the fastest is r.tmin); with REPS = 2 this is the slower repetition
function other_times(r)
    ts = filter(isfinite, collect(r.times))
    isempty(ts) || deleteat!(ts, argmin(ts))
    return ts
end

# Left panel: the time of every plan (solid point = fastest repetition, see-through points = the other repetitions, a bar from the fastest to the slowest);
# x = the dimension sets (sorted by mean time), y = time in seconds (log), one colour per tree.
function plot_bench_times(rows)
    order = dims_order(rows)
    n = length(order)
    xpos = Dict(d => i for (i, d) in enumerate(order))
    ylims, yticks = log_time_axis(rows)
    p = plot(; xlabel = "(χenv, χpeps, D), sorted by mean time", ylabel = "time of the contraction [s]", yscale = :log10, ylims, yticks, legend = :topleft,
        title = "time per plan", xticks = (1:n, dims_label.(order)), xrotation = 45, xlims = (0.5, n + 0.5), minorgrid = true, gridalpha = 0.25, minorgridalpha = 0.12)
    for (k, tk) in enumerate(TREE_KINDS)
        pts = sort([r for r in rows if isfinite(r.tmin) && tree_kind(r.source) == tk.kind]; by = r -> xpos[bench_dims(r)])
        isempty(pts) && continue
        xo = Float64[]; yo = Float64[]; xb = Float64[]; yb = Float64[]
        for r in pts
            x = xpos[bench_dims(r)] + dodge(k)
            ts = other_times(r)
            for t in ts
                push!(xo, x); push!(yo, t)
            end
            isempty(ts) || (append!(xb, (x, x, NaN)); append!(yb, (r.tmin, maximum(ts), NaN)))
        end
        isempty(xb) || plot!(p, xb, yb; color = tk.color, linewidth = 3, linealpha = 0.5, label = "")
        isempty(xo) || scatter!(p, xo, yo; color = tk.color, marker = tk.marker, markersize = 7, markeralpha = 0.35, markerstrokewidth = 0, label = "")
        scatter!(p, [xpos[bench_dims(r)] + dodge(k) for r in pts], [r.tmin for r in pts]; color = tk.color,
            marker = tk.marker, markersize = 7, markerstrokecolor = :white, markerstrokewidth = 1, label = tk.kind)
    end
    return p
end

# Right panel: the same points, but y = (time - mean time of this dimension set) / mean time, in percent. The mean is over the (fastest repetitions of the) plans of the set
# that have a time. Solid point = fastest repetition, see-through points = the other repetitions, and a bar from the fastest to the slowest repetition of the plan
# (the bar is as long as the real spread: a plan whose repetitions differ by 1 % has a bar of 1 % of the mean on this axis, which is only a few pixels).
# A set with only one plan has no deviation and is left out.
function plot_bench_deviation(rows)
    order = dims_order(rows)
    n = length(order)
    xpos = Dict(d => i for (i, d) in enumerate(order))
    means = Dict{Any,Float64}()
    for d in order
        v = [r.tmin for r in rows if isfinite(r.tmin) && bench_dims(r) == d]
        length(v) >= 2 && (means[d] = sum(v) / length(v))
    end
    p = plot(; xlabel = "(χenv, χpeps, D), sorted by mean time", ylabel = "deviation from the mean time [%]", legend = false,
        title = "deviation from the mean of the dimension set (bar: fastest to slowest repetition)", xticks = (1:n, dims_label.(order)), xrotation = 45, xlims = (0.5, n + 0.5),
        gridalpha = 0.25)
    hline!(p, [0.0]; color = :black, linewidth = 1, label = "")
    for (k, tk) in enumerate(TREE_KINDS)
        pts = [r for r in rows if isfinite(r.tmin) && tree_kind(r.source) == tk.kind && haskey(means, bench_dims(r))]
        isempty(pts) && continue
        m(r) = means[bench_dims(r)]
        xo = Float64[]; yo = Float64[]; xb = Float64[]; yb = Float64[]
        for r in pts
            x = xpos[bench_dims(r)] + dodge(k)
            ts = other_times(r)
            for t in ts
                push!(xo, x); push!(yo, 100 * (t - m(r)) / m(r))
            end
            if !isempty(ts)
                append!(xb, (x, x, NaN))
                append!(yb, (100 * (r.tmin - m(r)) / m(r), 100 * (maximum(ts) - m(r)) / m(r), NaN))
            end
        end
        isempty(xb) || plot!(p, xb, yb; color = tk.color, linewidth = 3, linealpha = 0.5, label = "")
        isempty(xo) || scatter!(p, xo, yo; color = tk.color, marker = tk.marker, markersize = 7, markeralpha = 0.35, markerstrokewidth = 0, label = "")
        scatter!(p, [xpos[bench_dims(r)] + dodge(k) for r in pts], [100 * (r.tmin - m(r)) / m(r) for r in pts];
            color = tk.color, marker = tk.marker, markersize = 7, markerstrokecolor = :white, markerstrokewidth = 1, label = tk.kind)
    end
    return p
end

# ONE figure with the two panels next to each other
function make_times_figure(rows)
    return panel_figure([plot_bench_times(rows), plot_bench_deviation(rows)]; layout = (1, 2), size = (1900, 760), left_margin = 10mm, bottom_margin = 12mm, top_margin = 4mm,
        plot_title = bench_label(rows), plot_titlefontsize = 10)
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
    return [(reuse = r, manual = man[plan_id(r)]) for r in rows_of(rows, "reuse") if haskey(man, plan_id(r))]
end

# Reuse against manual, for the plans made for ONE RAM budget (ram). Two panels:
#   left:  time of every plan, filled marker = reuse, open marker = manual (same colour and marker shape = same tree), a thin line joins the two of one plan
#   right: (t_manual - t_reuse) / t_reuse in percent: > 0 means that manual is slower
# x = the dimension sets, sorted by the mean reuse time.
function plot_allocator_pair(pairs, ram)
    dims = unique(bench_dims(p.reuse) for p in pairs)
    meanreuse(d) = (v = [p.reuse.tmin for p in pairs if bench_dims(p.reuse) == d]; sum(v) / length(v))
    order = sort(dims; by = meanreuse)
    n = length(order)
    xpos = Dict(d => i for (i, d) in enumerate(order))
    ylims, yticks = log_time_axis(vcat([p.reuse for p in pairs], [p.manual for p in pairs]))
    common = (; xticks = (1:n, dims_label.(order)), xrotation = 45, xlims = (0.5, n + 0.5), gridalpha = 0.25, xlabel = "(χenv, χpeps, D), sorted by mean reuse time")
    pt = plot(; ylabel = "time of the contraction [s]", yscale = :log10, ylims, yticks, legend = :topleft, minorgrid = true, minorgridalpha = 0.12,
        title = "plans for $(fmt_gib(ram)) GiB: filled = reuse, open = manual", common...)
    pr = plot(; ylabel = "(t_manual - t_reuse) / t_reuse [%]", legend = false, title = "plans for $(fmt_gib(ram)) GiB: > 0 means manual is slower", common...)
    hline!(pr, [0.0]; color = :black, linewidth = 1, label = "")
    for (k, tk) in enumerate(TREE_KINDS)
        ps = [p for p in pairs if tree_kind(p.reuse.source) == tk.kind]
        isempty(ps) && continue
        x = [xpos[bench_dims(p.reuse)] + dodge(k) for p in ps]
        tr = [p.reuse.tmin for p in ps]; tm = [p.manual.tmin for p in ps]
        plot!(pt, vcat([[xi - 0.025, xi + 0.025, NaN] for xi in x]...), vcat([[a, b, NaN] for (a, b) in zip(tr, tm)]...); color = tk.color, linewidth = 1, label = "")
        scatter!(pt, x .- 0.025, tr; color = tk.color, marker = tk.marker, markersize = 7, markerstrokecolor = :white, markerstrokewidth = 1, label = tk.kind)
        scatter!(pt, x .+ 0.025, tm; color = :white, marker = tk.marker, markersize = 7, markerstrokecolor = tk.color, markerstrokewidth = 2, label = "")
        scatter!(pr, x, 100 .* (tm .- tr) ./ tr; color = tk.color, marker = tk.marker, markersize = 7, markerstrokecolor = :white, markerstrokewidth = 1, label = tk.kind)
    end
    return pt, pr
end

# ONE figure: one row of two panels (plot_allocator_pair) per RAM budget that has plans timed with both allocators; nothing if there is none
function make_allocator_figure(rows)
    pairs = allocator_pairs(rows)
    rams = sort(unique(p.reuse.ram_gib for p in pairs))
    isempty(rams) && return nothing
    panels = Any[]
    for ram in rams
        append!(panels, plot_allocator_pair([p for p in pairs if p.reuse.ram_gib == ram], ram))
    end
    height = 120 + 620 * length(rams)
    return panel_figure(panels; layout = (length(rams), 2), size = (1900, height), left_margin = 10mm, bottom_margin = 12mm, top_margin = 4mm,
        plot_title = bench_label(rows) * "\nreuse against manual: same tree and same cuts, only the allocator differs", plot_titlefontsize = 10,
        plot_titlevspan = 100 / height)       # room for the 3 lines of the title
end

# Mock against real environment: the same plan (dimensions, tree, cuts, RAM budget) and allocator timed once on the mock environment and once on
# the real one (the :validate profile, run twice). One row of two panels per allocator:
#   left:  time of every plan, filled marker = mock, open marker = real (same colour and marker = same tree), a thin line joins the two of one plan
#   right: (t_real - t_mock) / t_mock in percent (> 0: the real environment is slower)
# x = the dimension sets, sorted by the mean mock time. nothing if no plan was timed on both.
function make_env_figure(rows)
    ok = [r for r in rows if isfinite(r.tmin)]
    mock = Dict((plan_id(r), r.alloc) => r for r in ok if startswith(r.env, "mock"))
    pairs = [(a = mock[(plan_id(r), r.alloc)], b = r) for r in ok if startswith(r.env, "real") && haskey(mock, (plan_id(r), r.alloc))]
    isempty(pairs) && return nothing
    panels = Any[]
    allocs = sort(unique(p.a.alloc for p in pairs))
    for alloc in allocs
        ps_all = [p for p in pairs if p.a.alloc == alloc]
        dims = unique(bench_dims(p.a) for p in ps_all)
        meanmock(d) = (v = [p.a.tmin for p in ps_all if bench_dims(p.a) == d]; sum(v) / length(v))
        order = sort(dims; by = meanmock)
        n = length(order)
        xpos = Dict(d => i for (i, d) in enumerate(order))
        ylims, yticks = log_time_axis(vcat([p.a for p in ps_all], [p.b for p in ps_all]))
        common = (; xticks = (1:n, dims_label.(order)), xrotation = 45, xlims = (0.5, n + 0.5), gridalpha = 0.25, xlabel = "(χenv, χpeps, D), sorted by mean mock time")
        pt = plot(; ylabel = "time of the contraction [s]", yscale = :log10, ylims, yticks, legend = :topleft, minorgrid = true, minorgridalpha = 0.12,
            title = "allocator $alloc: filled = mock, open = real", common...)
        pr = plot(; ylabel = "(t_real - t_mock) / t_mock [%]", legend = false, title = "allocator $alloc: > 0 means the real environment is slower", common...)
        hline!(pr, [0.0]; color = :black, linewidth = 1, label = "")
        for (k, tk) in enumerate(TREE_KINDS)
            ps = [p for p in ps_all if tree_kind(p.a.source) == tk.kind]
            isempty(ps) && continue
            x = [xpos[bench_dims(p.a)] + dodge(k) for p in ps]
            ta = [p.a.tmin for p in ps]; tb = [p.b.tmin for p in ps]
            plot!(pt, vcat([[xi - 0.025, xi + 0.025, NaN] for xi in x]...), vcat([[a, b, NaN] for (a, b) in zip(ta, tb)]...); color = tk.color, linewidth = 1, label = "")
            scatter!(pt, x .- 0.025, ta; color = tk.color, marker = tk.marker, markersize = 7, markerstrokecolor = :white, markerstrokewidth = 1, label = tk.kind)
            scatter!(pt, x .+ 0.025, tb; color = :white, marker = tk.marker, markersize = 7, markerstrokecolor = tk.color, markerstrokewidth = 2, label = "")
            scatter!(pr, x, 100 .* (tb .- ta) ./ ta; color = tk.color, marker = tk.marker, markersize = 7, markerstrokecolor = :white, markerstrokewidth = 1, label = tk.kind)
        end
        append!(panels, (pt, pr))
    end
    height = 120 + 620 * length(allocs)
    return panel_figure(panels; layout = (length(allocs), 2), size = (1900, height), left_margin = 10mm, bottom_margin = 12mm, top_margin = 4mm,
        plot_title = bench_label([p.a for p in pairs]) * "\nmock against real environment: same plan and allocator, only the environment differs",
        plot_titlefontsize = 10, plot_titlevspan = 100 / height)
end

# One row per plan, allocator and environment kind: when a plan was timed in several runs, all repetitions are kept together in times and tmin is the fastest of them
function pool_repetitions(rows)
    groups = Dict{Any,Vector{NamedTuple}}()
    for r in rows
        isfinite(r.tmin) && push!(get!(groups, (plan_id(r), r.alloc, startswith(r.env, "mock") ? "mock" : "real"), NamedTuple[]), r)
    end
    out = NamedTuple[]
    for g in values(groups)
        times = reduce(vcat, [r.times for r in g])
        push!(out, merge(first(sort(g; by = r -> r.tmin)), (; times, tmin = minimum(times))))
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
    rows = pool_repetitions(read_bench_results(path))
    of_env = [r for r in rows if startswith(r.env, BENCH_ENVIRONMENT)]
    of_alloc = rows_of(of_env, BENCH_ALLOCATOR)
    for ram in sort(unique(r.ram_gib for r in of_alloc))
        save_bench_figure(() -> make_times_figure([r for r in of_alloc if r.ram_gib == ram]), script, "times_$(BENCH_MACHINE)_$(fmt_gib(ram))GiB")
    end
    save_bench_figure(() -> make_allocator_figure(of_env), script, "allocators_$BENCH_MACHINE")
    save_bench_figure(() -> make_env_figure(rows), script, "mock_vs_real_$BENCH_MACHINE")
    return nothing
end

# ======================================================================================================================
# The cost of slicing: for one tree the time against the number of slices and the peak memory against the model peak, with the RAM budgets next to each other.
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

dims_str(d) = "($(d[1]),$(d[2]),$(d[3]))"
gc_color(g) = get(GC_COLORS, g, :gray)

# time / time of the plan with k_min cuts (same set and gc_every) against slices / slices of that plan, one line per set and gc_every, log-log
function time_panel(rows, title)
    p = plot(; title, xlabel = "slices / slices at k_min", ylabel = "time / time at k_min", xscale = :log10, yscale = :log10, legend = :topleft, legendfontsize = 7,
             titlefontsize = 10, gridalpha = 0.25, minorgrid = true, minorgridalpha = 0.1, yticks = ([0.5, 0.7, 1, 1.2, 1.5, 2, 3, 5], ["0.5", "0.7", "1", "1.2", "1.5", "2", "3", "5"]))
    hline!(p, [1.0]; color = :black, linewidth = 1, label = "")
    sets = sort(unique(r.dims for r in rows); by = d -> d)
    marks = [:circle, :square, :diamond, :utriangle, :dtriangle, :star5, :hexagon]
    for (i, d) in enumerate(sets), g in sort(unique(r.gc for r in rows))
        rr = sort([r for r in rows if r.dims == d && r.gc == g]; by = r -> r.slices)
        ref = findfirst(r -> r.k == r.kmin, rr)
        (ref === nothing || length(rr) < 2) && continue
        r0 = rr[ref]
        plot!(p, [r.slices / r0.slices for r in rr], [r.time / r0.time for r in rr]; color = gc_color(g), marker = marks[mod1(i, length(marks))], markersize = 5,
              markerstrokewidth = 0, linealpha = 0.5, linestyle = g == 1 ? :solid : :dash, label = "$(dims_str(d)), gc_every $g")
    end
    return p
end

# peak resident memory against the model peak, the memory rule and the least-squares line (gc_every = 1)
function memory_panel(rows, title)
    p = plot(; title, xlabel = "model peak (GiB)", ylabel = "peak resident memory of the run (GiB)", legend = :topleft, legendfontsize = 7, titlefontsize = 10, gridalpha = 0.25)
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
    dir = joinpath(BENCH_DATA_DIR, script)
    isdir(dir) || return @warn "no folder $dir"
    # the RAM budgets are in the file names, for example results_current_3GiB.tsv
    found = [match(r"^results_(.+)_([0-9.]+)GiB\.tsv$", file) for file in readdir(dir)]
    rams = sort([parse(Float64, m.captures[2]) for m in found if m !== nothing && m.captures[1] == SLICING_TREE])
    runs = [(; ram, rows = read_slicing(joinpath(dir, "results_$(slicing_label(SLICING_TREE, ram)).tsv"))) for ram in rams]
    filter!(r -> !isempty(r.rows), runs)
    isempty(runs) && return @warn "no timed plan of the tree $SLICING_TREE in $dir"
    panels = vcat([time_panel(r.rows, "time against slices, RAM budget $(fmt_gib(r.ram)) GiB") for r in runs],
                  [memory_panel(r.rows, "memory against model peak, RAM budget $(fmt_gib(r.ram)) GiB") for r in runs])
    n = length(runs)
    save_bench_figure(script, "slicing_cost_$SLICING_TREE") do
        panel_figure(panels; layout = (2, n), size = (800 * n, 1300), left_margin = 8mm, bottom_margin = 8mm,
                     plot_title = "slicing cost of the tree $SLICING_TREE (mock environment, reuse allocator): one marker shape per dimension set (χenv, χpeps, D)")
    end
    return nothing
end

plot_benchmark()
plot_slicing()
