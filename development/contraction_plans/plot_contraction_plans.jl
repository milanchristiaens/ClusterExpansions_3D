# All figures of the contraction plans, made from the data only: the benchmark of the plans (benchmark_contract_onesite.jl, which also uses the first part of this file for its results.csv and
# its own figures) and the cost of slicing (slicing_cost.jl). Run as a script it makes the figures of both again; nothing is timed, and times of different machines are not mixed.

ENV["GKSwstype"] = "nul"     # no plot window: the plots are only saved to a file
using Plots, Printf
using Plots.PlotMeasures # for `mm`, used for plot margins
include(joinpath(@__DIR__, "..", "tools", "save_figure.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
# the benchmark
const BENCH_RUNS = nothing          # nothing = every run folder; or a list of names, for example ["20261121_0230", "20261121_1700"]
const BENCH_MACHINE = "hortense"    # only run folders measured on this machine ("hortense" or "laptop"; the line MACHINE = ... of their settings.txt)
const BENCH_RAM_GIBS = nothing      # the RAM budgets of the plans of the combined figures: nothing = every budget in the data (one figure per budget); or a list, for example [3, 29]
const BENCH_ALLOCATOR = "reuse"     # the allocator of the plans in the combined figure (reuse: the default of contract_onesite_auto)
const BENCH_ENVIRONMENT = "mock"    # "mock" or "real": the environment of the plans in the combined figure (beginning of the column env of results.csv)
const BENCH_PER_RUN = true          # false = only the combined figure
# the cost of slicing
const SLICING_RUNS = nothing        # nothing = every run folder (per RAM budget the newest one is drawn); or a list of names, for example ["20261130_1100", "20261130_1105"]
const SLICING_TREE = "current"      # only run folders of this tree (the line TREE = ... of settings.txt)
const GC_COLORS = Dict(1 => :royalblue, 10 => :darkorange)    # colour of a gc_every (any other value gets gray)
const RULE = (baseline = 1.4, factor = 2.7)                   # the memory rule of ONESITE_RAM_RULES (reuse): rss = baseline + factor × model peak
# ======================================================================================================================

# ======================================================================================================================
# Where the data of a script goes: data/contraction_plans/<script name>/<run>/
# ======================================================================================================================
# Every script has ONE folder, every run of the script is a subfolder named by the date and time of the run
# (for example 20261111_2230), with all files of that run in it (results.csv, settings.txt, the plots). RUN_DIR in the script is the name of such a run folder.
const BENCH_DATA_DIR = normpath(joinpath(@__DIR__, "..", "..", "data", "contraction_plans"))      # <repo>/data/contraction_plans

# A new run folder (date and time of now) of the script; it is created. script_file is @__FILE__ of the script.
function bench_run_dir(script_file)
    dir = joinpath(BENCH_DATA_DIR, splitext(basename(script_file))[1], Libc.strftime("%Y%m%d_%H%M", time()))
    mkpath(dir)
    return dir
end

# The run folder with this name (the RUN_DIR of the script); an error that lists the existing run folders if there is none.
function existing_bench_run_dir(script_file, name)
    base = joinpath(BENCH_DATA_DIR, splitext(basename(script_file))[1])
    dir = joinpath(base, name)
    isdir(dir) && return dir
    runs = isdir(base) ? sort(filter(d -> isdir(joinpath(base, d)), readdir(base))) : String[]
    error("RUN_DIR = \"$name\": there is no folder $dir. Run folders of this script: " * (isempty(runs) ? "none" : join(runs, ", ")))
end

# ======================================================================================================================
# results.csv: one row per timed plan
# ======================================================================================================================
# The columns are the fields of BENCH_HEADER: bond dimensions, plan name/source/RAM budget/cuts/slices, cost model, the times of every repetition, memory (GiB),
# allocator, environment, BLAS threads, fingerprint and value of the contraction, check, and note (empty, or why the plan was skipped or failed)
const BENCH_HEADER = "chi_env,chi_peps,D,name,source,ram_gib,cuts,slices,flops,peak_gib,times_s,tracked_gib,rss_gib,pool_gib,allocator,env,blas_threads,env_fp,value_re,value_im,check,note"
const BENCH_NCOLS = 22

# Append one row (a NamedTuple with the fields below) to results.csv; the file is closed after every row, so the data is on disk.
# r.tmin and r.times: tmin is not written, it is recomputed when reading.
function append_bench_row(path, r)
    note = replace(String(r.note), ',' => ';', '\n' => ' ', '\r' => ' ')
    fields = (r.chi_env, r.chi_peps, r.D, r.name, r.source, r.ram_gib, r.cuts, r.slices, r.flops, r.peak, join(r.times, " "), r.tracked, r.rss, r.pool,
              r.alloc, r.env, r.blas, r.fp, r.re, r.im, r.check, note)
    open(path, "a") do io
        println(io, join(fields, ","))
    end
    return nothing
end

# Read results.csv back into a Vector of NamedTuples with the fields
#   chi_env, chi_peps, D, name, source, ram_gib, cuts, slices, flops, peak, times (Vector), tmin (fastest repetition, NaN if none), tracked, rss, pool, alloc, env, blas, fp, re, im, check, note
# A line that is cut off (for example because the computer was switched off while writing) is ignored.
function read_bench_results(path)
    rows = NamedTuple[]
    isfile(path) || return rows
    for line in Iterators.drop(eachline(path), 1)
        isempty(strip(line)) && continue
        p = split(line, ','; limit = BENCH_NCOLS)
        length(p) == BENCH_NCOLS || continue
        num(i) = (s = strip(p[i]); isempty(s) ? NaN : parse(Float64, s))
        times = isempty(strip(p[11])) ? Float64[] : parse.(Float64, split(strip(p[11])))
        push!(rows, (; chi_env = parse(Int, p[1]), chi_peps = parse(Int, p[2]), D = parse(Int, p[3]), name = String(p[4]), source = String(p[5]), ram_gib = num(6),
            cuts = String(p[7]), slices = num(8), flops = num(9), peak = num(10), times, tmin = isempty(times) ? NaN : minimum(times),
            tracked = num(12), rss = num(13), pool = num(14), alloc = String(p[15]), env = String(p[16]), blas = round(Int, num(17)), fp = num(18),
            re = num(19), im = num(20), check = num(21), note = String(strip(p[22]))))
    end
    return rows
end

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

# "TREE_CURRENT" -> "current", "OPT_TRUE" -> "opt-true", "ome-flops-sliced" -> "ome-flops", "ome-sc23-sliced" (any number) -> "ome-sc",
# "ome-flops-mincuts" -> "ome-flops-mincuts", "ome-sc23-mincuts" -> "ome-sc-mincuts"; anything else is returned as it is
function tree_kind(source)
    source == "TREE_CURRENT" && return "current"
    source == "OPT_TRUE" && return "opt-true"
    endswith(source, "-mincuts") && return (startswith(source, "ome-flops") ? "ome-flops" : "ome-sc") * "-mincuts"
    startswith(source, "ome-flops") && return "ome-flops"
    startswith(source, "ome-sc") && return "ome-sc"
    return String(source)
end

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
function bench_label(rows; nruns = 0)
    ok = filter(r -> isfinite(r.tmin), rows)
    isempty(ok) && return "no finished plan"
    uniq(f) = join(sort(unique(string(f(r)) for r in ok)), "/")
    reps = maximum(length(r.times) for r in ok)
    timetext = nruns > 0 ? "time = fastest of all repetitions of $nruns runs (solid = fastest, see-through = the others)" : "time = fastest of $reps repetitions"
    return "contract_onesite (27 tensors, dense), environment: $(uniq(r -> r.env)), plans made for RAM budget $(uniq(r -> r.ram_gib)) GiB, allocator $(uniq(r -> r.alloc)), " *
           "BLAS threads $(uniq(r -> r.blas)), $timetext\n" *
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
    p = plot(; xlabel = "(χenv, χpeps, D), sorted by mean time", ylabel = "(time - mean of the set) / mean of the set [%]", legend = false,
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
function make_times_figure(rows; nruns = 0)
    return plot(plot_bench_times(rows), plot_bench_deviation(rows); layout = (1, 2), size = (1900, 760), left_margin = 10mm, bottom_margin = 12mm, top_margin = 4mm,
        plot_title = bench_label(rows; nruns), plot_titlefontsize = 10)
end

# ======================================================================================================================
# Reuse against manual allocator, and time against RAM budget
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

fmt_gib(x) = isinteger(x) ? string(Int(x)) : string(x)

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
    return plot(panels...; layout = (length(rams), 2), size = (1900, height), left_margin = 10mm, bottom_margin = 12mm, top_margin = 4mm,
        plot_title = bench_label(rows) * "\nreuse against manual: same tree and same cuts, only the allocator differs", plot_titlefontsize = 10,
        plot_titlevspan = 100 / height)       # room for the 3 lines of the title
end

# Time against RAM budget for ONE dimension set: x = RAM budget of the plan (log axis, ticks at the budgets), y = time (log).
# One step line per tree and allocator (solid + filled markers = reuse, dashed + open markers = manual): a tree keeps its time until a larger
# budget allows a plan with fewer cuts (a plan that is the same for several budgets is only in the file once, for the smallest one), so the line
# is drawn as a step and carried on to the largest budget of the panel. The number next to a marker is the number of slices of that plan.
function plot_ram_panel(rows, d)
    sel = [r for r in rows if isfinite(r.tmin) && bench_dims(r) == d]
    rams = sort(unique(r.ram_gib for r in sel))
    xmax = maximum(rams)
    ylims, yticks = log_time_axis(sel)
    p = plot(; title = "(χenv, χpeps, D) = ($(dims_label(d)))", xlabel = "RAM budget of the plan [GiB]", ylabel = "time [s]", xscale = :log10, yscale = :log10,
        xticks = (rams, fmt_gib.(rams)), xlims = (minimum(rams) / 1.4, xmax * 1.4), ylims, yticks, legend = :outertopright, gridalpha = 0.25)
    for tk in TREE_KINDS, (alloc, ls, open_marker) in (("reuse", :solid, false), ("manual", :dash, true))
        pts = sort([r for r in sel if tree_kind(r.source) == tk.kind && r.alloc == alloc]; by = r -> r.ram_gib)
        isempty(pts) && continue
        xs = [r.ram_gib for r in pts]; ys = [r.tmin for r in pts]
        plot!(p, vcat(xs, xmax), vcat(ys, ys[end]); seriestype = :steppost, color = tk.color, linestyle = ls, linewidth = 2, label = "")
        scatter!(p, xs, ys; color = open_marker ? :white : tk.color, marker = tk.marker, markersize = 7, markerstrokecolor = open_marker ? tk.color : :white,
            markerstrokewidth = open_marker ? 2 : 1, label = "$(tk.kind), $alloc")
        annotate!(p, [(x * 1.08, y, text(string(round(Int, r.slices)), 7, tk.color, :left)) for (x, y, r) in zip(xs, ys, pts)])
    end
    return p
end

# ONE figure: one panel (plot_ram_panel) per dimension set that has plans for at least two RAM budgets; nothing if there is none
function make_ram_figure(rows)
    ok = filter(r -> isfinite(r.tmin), rows)
    dims = [d for d in dims_order(ok) if length(unique(r.ram_gib for r in ok if bench_dims(r) == d)) >= 2]
    isempty(dims) && return nothing
    ncol = min(length(dims), 3)
    nrow = cld(length(dims), ncol)
    height = 120 + 560 * nrow
    return plot([plot_ram_panel(ok, d) for d in dims]...; layout = (nrow, ncol), size = (max(900 * ncol, 1500), height), left_margin = 10mm, bottom_margin = 10mm,
        top_margin = 4mm, plot_title = bench_label(rows) * "\ntime against the RAM budget the plan was made for (number = slices)", plot_titlefontsize = 10,
        plot_titlevspan = 100 / height)       # room for the 3 lines of the title
end

# Time against the number of slices, for the plans made for ONE RAM budget (ram; 3 GiB is the budget of all compare runs), all dimension sets in one figure
# One colour per dimension set, one marker per tree. Left: the time itself (log-log). Right: the time divided by the time of the plan with the
# fewest slices of the same set (and, for a draw, the fastest of those), so that the sets lie on top of each other and the trend within a set is visible.
# The numbers printed by plot_benchmark_runs: the slope of log(time) against log(slices) per set. nothing if there is no plan of this budget.
function make_slices_figure(rows; ram = 3)
    sel = [r for r in rows if isfinite(r.tmin) && r.ram_gib == ram && isfinite(r.slices)]
    isempty(sel) && return nothing
    order = dims_order(sel)
    colors = Dict(d => palette(:tab10)[mod1(i, 10)] for (i, d) in enumerate(order))
    p1 = plot(; title = "time against slices (plans for $(fmt_gib(ram)) GiB)", xlabel = "number of slices", ylabel = "time of the contraction [s]",
        xscale = :log10, yscale = :log10, legend = :outertopright, gridalpha = 0.25, minorgrid = true, minorgridalpha = 0.1)
    # ticks of the ratio axes at 1, 2, 5, 10, ... (plain numbers instead of 10^0.5)
    rx = [r.slices / minimum(q.slices for q in sel if bench_dims(q) == bench_dims(r)) for r in sel]
    ry = [r.tmin / minimum(q.tmin for q in sel if bench_dims(q) == bench_dims(r)) for r in sel]
    ratio_ticks(v) = (t = [m * 10.0^k for k in 0:ceil(Int, log10(max(maximum(v), 1.0))) for m in (1, 2, 5) if m * 10.0^k <= 1.5 * maximum(v)];
                      (t, [string(isinteger(x) ? Int(x) : x) for x in t]))
    p2 = plot(; title = "relative to the plan with the fewest slices of the same set", xlabel = "number of slices / fewest slices of the set",
        ylabel = "time / time of that plan", xscale = :log10, yscale = :log10, legend = false, gridalpha = 0.25, minorgrid = true, minorgridalpha = 0.1,
        xticks = ratio_ticks(rx), yticks = ratio_ticks(ry))
    hline!(p2, [1.0]; color = :black, linewidth = 1, label = "")
    for d in order
        rd = [r for r in sel if bench_dims(r) == d]
        r0 = sort(rd; by = r -> (r.slices, r.tmin))[1]
        scatter!(p1, [NaN], [NaN]; color = colors[d], marker = :circle, markerstrokewidth = 0, label = "($(dims_label(d)))")   # legend: the set
        for tk in TREE_KINDS
            pts = [r for r in rd if tree_kind(r.source) == tk.kind]
            isempty(pts) && continue
            scatter!(p1, [r.slices for r in pts], [r.tmin for r in pts]; color = colors[d], marker = tk.marker, markersize = 6, markerstrokewidth = 0.5,
                markerstrokecolor = :white, label = "")
            scatter!(p2, [r.slices / r0.slices for r in pts], [r.tmin / r0.tmin for r in pts]; color = colors[d], marker = tk.marker, markersize = 6,
                markerstrokewidth = 0.5, markerstrokecolor = :white, label = "")
        end
    end
    # the markers of the trees, in grey, for the legend
    for tk in TREE_KINDS
        any(r -> tree_kind(r.source) == tk.kind, sel) && scatter!(p1, [NaN], [NaN]; color = :gray, marker = tk.marker, label = "tree: $(tk.kind)")
    end
    return plot(p1, p2; layout = (1, 2), size = (1900, 720), left_margin = 10mm, bottom_margin = 10mm, top_margin = 4mm,
        plot_title = bench_label(sel) * "\ncolour = (χenv, χpeps, D), marker = tree", plot_titlefontsize = 10, plot_titlevspan = 0.1)
end

# The slope of log(time) against log(slices) per dimension set (least squares; only sets with at least two different slice numbers): a slope near 1 means
# the time grows like the number of slices, near 0 that the slices do not matter
function slices_slopes(rows; ram = 3)
    sel = [r for r in rows if isfinite(r.tmin) && r.ram_gib == ram && isfinite(r.slices)]
    out = []
    for d in dims_order(sel)
        rd = [r for r in sel if bench_dims(r) == d]
        x = log.([r.slices for r in rd]); y = log.([r.tmin for r in rd])
        length(unique(x)) >= 2 || continue
        xm, ym = sum(x) / length(x), sum(y) / length(y)
        push!(out, (; dims = d, n = length(rd), slices = extrema([r.slices for r in rd]), slope = sum((x .- xm) .* (y .- ym)) / sum((x .- xm) .^ 2)))
    end
    return out
end

# Mock against real environment: the same plan (dimensions, tree, cuts, RAM budget) and allocator timed once on the mock environment and once on
# the real one (the :validate profile runs both, in two run folders: plot_benchmark_runs pools the run folders). One row of two panels per allocator:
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
    return plot(panels...; layout = (length(allocs), 2), size = (1900, height), left_margin = 10mm, bottom_margin = 12mm, top_margin = 4mm,
        plot_title = bench_label([p.a for p in pairs]) * "\nmock against real environment: same plan and allocator, only the environment differs",
        plot_titlefontsize = 10, plot_titlevspan = 100 / height)
end

# One row per plan (and allocator and environment kind) from the rows of several runs: the repetitions of all runs are kept together in times, tmin is the fastest of them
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

# The figure of make_times_figure for the rows of ONE allocator (nothing if that allocator has no finished plan)
times_figure_of(alloc) = rows -> (sub = rows_of(rows, alloc); isempty(sub) ? nothing : make_times_figure(sub))

# All plots that are made at the end of the benchmark: file name => function(rows) returning a plot, or nothing if there is no data for it. A new plot = a new entry here.
const BENCH_PLOTS = Pair{String,Function}[
    "benchmark_times_reuse.png" => times_figure_of("reuse"),
    "benchmark_times_manual.png" => times_figure_of("manual"),
    "benchmark_allocators.png" => make_allocator_figure,
    "benchmark_ram.png" => make_ram_figure,
    "benchmark_slices.png" => make_slices_figure,
]

# Makes every plot of BENCH_PLOTS from the rows and saves it in outdir. Every plot is made in its own try, so that a plot that cannot be made does not stop the others
# (the data is in results.csv: set RUN_DIR in the benchmark script to make the plots again).
function make_all_benchmark_plots(rows, outdir)
    if !any(r -> isfinite(r.tmin), rows)
        @warn "no finished plan in the results: no plots made (the plans were skipped or failed, see the note column of results.csv)"
        return nothing
    end
    for (file, makeplot) in BENCH_PLOTS
        try
            plt = makeplot(rows)
            if plt === nothing
                @info "Plot $file not made: no data for it in this run"
                continue
            end
            @info "Plot saved: $(save_figure(plt, joinpath(outdir, file)))"
        catch err
            @error "Plot $file failed, the data is in results.csv (set RUN_DIR to retry)" exception = (err, catch_backtrace())
        end
    end
    return nothing
end

# ======================================================================================================================
# The figures of the benchmark over all run folders
# ======================================================================================================================
# The machine of a run folder, from its settings.txt ("" if there is none)
function run_machine(dir)
    f = joinpath(dir, "settings.txt")
    isfile(f) || return ""
    m = match(r"MACHINE = (\w+)", read(f, String))
    return m === nothing ? "" : String(m.captures[1])
end

function plot_benchmark_runs()
    base = joinpath(BENCH_DATA_DIR, "benchmark_contract_onesite")
    isdir(base) || return @warn "no folder $base: copy the run folders of the benchmark first"
    names = BENCH_RUNS === nothing ? sort(filter(d -> isfile(joinpath(base, d, "results.csv")), readdir(base))) : BENCH_RUNS
    everything = NamedTuple[]     # all timed rows of the selected run folders (every allocator, environment and budget), for part 3
    nruns = 0                     # number of run folders of this machine
    for name in names
        dir = joinpath(base, name)
        mach = run_machine(dir)
        if mach != BENCH_MACHINE
            @info "run $name: machine \"$mach\", not \"$BENCH_MACHINE\": skipped"
            continue
        end
        rows = read_bench_results(joinpath(dir, "results.csv"))
        nruns += 1
        @info "run $name: $(count(r -> isfinite(r.tmin), rows)) timed plans"
        BENCH_PER_RUN && make_all_benchmark_plots(rows, dir)
        append!(everything, [r for r in rows if isfinite(r.tmin)])
    end
    # part 3: one row per (plan, allocator, environment kind), the fastest of the runs that timed it
    envkind(r) = startswith(r.env, "mock") ? "mock" : "real"
    best3 = Dict{Any, NamedTuple}()
    for r in everything
        k = (plan_id(r), r.alloc, envkind(r))
        (!haskey(best3, k) || r.tmin < best3[k].tmin) && (best3[k] = r)
    end
    rows3 = collect(values(best3))
    for (file, fig) in (("all_runs_allocators_$(BENCH_MACHINE).png", () -> make_allocator_figure([r for r in rows3 if envkind(r) == BENCH_ENVIRONMENT])),
                        ("all_runs_mock_vs_real_$(BENCH_MACHINE).png", () -> make_env_figure(rows3)))
        try
            plt = fig()
            plt === nothing ? @info("$file not made: no plan was timed both ways") : @info("Plot saved: $(save_figure(plt, joinpath(base, file)))")
        catch err
            @error "$file failed" exception = (err, catch_backtrace())
        end
    end
    # the time against the RAM budget of the plans, over all run folders (the 3 GiB and the 29 GiB plans come from different runs)
    file = "all_runs_ram_$(BENCH_ALLOCATOR)_$(BENCH_MACHINE).png"
    try
        sub = pool_repetitions(rows_of([r for r in everything if startswith(r.env, BENCH_ENVIRONMENT)], BENCH_ALLOCATOR))
        plt = make_ram_figure(sub)
        plt === nothing ? @info("$file not made: no dimension set has plans for two RAM budgets") : @info("Plot saved: $(save_figure(plt, joinpath(base, file)))")
    catch err
        @error "$file failed" exception = (err, catch_backtrace())
    end
    # per RAM budget: the times figure (all repetitions of all runs) and the slices figure (the fastest of the runs per plan) of the plans of this budget
    budgets = BENCH_RAM_GIBS === nothing ? sort(unique(r.ram_gib for r in everything if r.alloc == BENCH_ALLOCATOR && startswith(r.env, BENCH_ENVIRONMENT))) : BENCH_RAM_GIBS
    isempty(budgets) && return @warn "no timed plan for the combined figures (machine $BENCH_MACHINE, allocator $BENCH_ALLOCATOR, environment $BENCH_ENVIRONMENT)"
    for ram in budgets
        tag = "$(BENCH_MACHINE)_$(fmt_gib(ram))GiB"
        file = "all_runs_times_$(BENCH_ALLOCATOR)_$tag.png"
        try
            sub = pool_repetitions(rows_of([r for r in everything if r.ram_gib == ram && startswith(r.env, BENCH_ENVIRONMENT)], BENCH_ALLOCATOR))
            if isempty(sub)
                @info "$file not made: no plan with allocator $BENCH_ALLOCATOR"
            else
                @info "Plot saved: $(save_figure(make_times_figure(sub; nruns), joinpath(base, file))) ($(length(sub)) plans)"
            end
        catch err
            @error "$file failed" exception = (err, catch_backtrace())
        end
        best = Dict{Any, NamedTuple}()
        for r in everything
            (r.alloc == BENCH_ALLOCATOR && startswith(r.env, BENCH_ENVIRONMENT) && r.ram_gib == ram) || continue
            k = plan_id(r)
            (!haskey(best, k) || r.tmin < best[k].tmin) && (best[k] = r)
        end
        rows = collect(values(best))
        fig = make_slices_figure(rows; ram)
        if fig === nothing
            @info "all_runs_slices_$tag not made: no plan with slices"
        else
            @info "Plot saved: $(save_figure(fig, joinpath(base, "all_runs_slices_$tag.png"))) ($(length(rows)) plans of $(length(unique(bench_dims.(rows)))) dimension sets)"
        end
        println("\nslope of log(time) against log(slices) per dimension set (plans for $ram GiB, $BENCH_ALLOCATOR, $BENCH_ENVIRONMENT, $BENCH_MACHINE):")
        println(rpad("(χenv, χpeps, D)", 18), rpad("plans", 7), rpad("slices", 16), "slope")
        for s in slices_slopes(rows; ram)
            println(rpad("($(dims_label(s.dims)))", 18), rpad(s.n, 7), rpad("$(Int(s.slices[1]))-$(Int(s.slices[2]))", 16), @sprintf("%.2f", s.slope))
        end
    end
    return nothing
end

# ======================================================================================================================
# The cost of slicing: for every run folder (one tree at one RAM budget) the time against the number of slices and the peak memory against the model peak.
# Run folders with the same tree and different RAM budgets are drawn next to each other in one figure.
# ======================================================================================================================
# One row per line of results.tsv (rows without a time, skipped or failed plans, are dropped)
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

# (tree, RAM budget) of a run folder, from the first line of its summary.txt ("Slicing cost of the tree current at 3.0 GiB ...") or its settings.txt
function run_setting(dir)
    f = joinpath(dir, "settings.txt")
    txt = isfile(f) ? read(f, String) : ""
    t = match(r"TREE = (\w+)", txt); r = match(r"RAM_GIB = ([0-9.]+)", txt)
    return (t === nothing ? "" : String(t.captures[1]), r === nothing ? NaN : parse(Float64, r.captures[1]))
end

dims_str(d) = "($(d[1]),$(d[2]),$(d[3]))"
gc_color(g) = get(GC_COLORS, g, :gray)

# time / time of the plan with k_min cuts (same set and gc_every) against slices / slices of that plan, one line per set and gc_every, log-log
function time_panel(rows, title)
    p = plot(; title, xlabel = "slices / slices at k_min", ylabel = "time / time at k_min", xscale = :log10, yscale = :log10, legend = :topleft, legendfontsize = 7,
             titlefontsize = 10, gridalpha = 0.25, minorgrid = true, minorgridalpha = 0.1)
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

function plot_slicing_runs()
    base = joinpath(BENCH_DATA_DIR, "slicing_cost")
    isdir(base) || return @warn "no folder $base: copy the run folders of slicing_cost.jl first"
    names = SLICING_RUNS === nothing ? sort(filter(d -> isfile(joinpath(base, d, "results.tsv")), readdir(base))) : SLICING_RUNS
    bytree = Dict{String, Vector{Any}}()
    for name in names
        dir = joinpath(base, name)
        tree, ram = run_setting(dir)
        tree == SLICING_TREE || (@info "run $name: tree \"$tree\", not \"$SLICING_TREE\": skipped"; continue)
        isfinite(ram) || (@info "run $name: no RAM budget in settings.txt: skipped"; continue)
        rows = read_slicing(joinpath(dir, "results.tsv"))
        isempty(rows) && (@info "run $name: no timed plan"; continue)
        push!(get!(bytree, tree, Any[]), (; name, ram, rows))
    end
    # one run per RAM budget: the newest run folder (the names are dates)
    newest = Dict{Float64, Any}()
    for r in get(bytree, SLICING_TREE, Any[])
        (!haskey(newest, r.ram) || r.name > newest[r.ram].name) && (newest[r.ram] = r)
    end
    runs = sort(collect(values(newest)); by = r -> r.ram)
    isempty(runs) && return @warn "no run folder of the tree $SLICING_TREE in $base"
    panels = []
    for r in runs
        push!(panels, time_panel(r.rows, "time against slices, RAM budget $(r.ram) GiB (run $(r.name))"))
    end
    for r in runs
        push!(panels, memory_panel(r.rows, "memory against model peak, RAM budget $(r.ram) GiB"))
    end
    n = length(runs)
    fig = plot(panels...; layout = (2, n), size = (800 * n, 1300), left_margin = 8mm, bottom_margin = 8mm,
               plot_title = "slicing cost of the tree $SLICING_TREE (mock environment, reuse allocator): one marker shape per dimension set (χenv, χpeps, D)")
    @info "Plot saved: $(save_figure(fig, joinpath(base, "slicing_cost_$(SLICING_TREE).png")))"
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    plot_benchmark_runs()
    plot_slicing_runs()
end
