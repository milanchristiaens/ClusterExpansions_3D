# The figures of slicing_cost.jl made from its data only: for every run folder (one tree at one RAM budget) the time against the number of slices and the peak memory
# against the model peak. Run folders with the same tree and different RAM budgets are drawn next to each other in one figure.

ENV["GKSwstype"] = "nul"     # no plot window: the plots are only saved to a file
using Plots, Printf
using Plots.PlotMeasures
include(joinpath(@__DIR__, "..", "profiling", "tools", "save_figure.jl"))   # save_figure: screen and thesis versions (PDF)

# ======================================================================================================================
# Settings
# ======================================================================================================================
const RUNS = nothing          # nothing = every run folder (per RAM budget the newest one is drawn); or a list of names, for example ["20261130_1100", "20261130_1105"]
const TREE = "current"        # only run folders of this tree (the line TREE = ... of settings.txt)
const GC_COLORS = Dict(1 => :royalblue, 10 => :darkorange)    # colour of a gc_every (any other value gets gray)
const RULE = (baseline = 1.4, factor = 2.7)                   # the memory rule of ONESITE_RAM_RULES (reuse): rss = baseline + factor × model peak
# ======================================================================================================================

const BASE = normpath(joinpath(@__DIR__, "..", "..", "data", "contraction_plans", "slicing_cost"))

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

function main()
    isdir(BASE) || error("no folder $BASE: copy the run folders of slicing_cost.jl first")
    names = RUNS === nothing ? sort(filter(d -> isfile(joinpath(BASE, d, "results.tsv")), readdir(BASE))) : RUNS
    bytree = Dict{String, Vector{Any}}()
    for name in names
        dir = joinpath(BASE, name)
        tree, ram = run_setting(dir)
        tree == TREE || (@info "run $name: tree \"$tree\", not \"$TREE\": skipped"; continue)
        isfinite(ram) || (@info "run $name: no RAM budget in settings.txt: skipped"; continue)
        rows = read_slicing(joinpath(dir, "results.tsv"))
        isempty(rows) && (@info "run $name: no timed plan"; continue)
        push!(get!(bytree, tree, Any[]), (; name, ram, rows))
    end
    # one run per RAM budget: the newest run folder (the names are dates)
    newest = Dict{Float64, Any}()
    for r in get(bytree, TREE, Any[])
        (!haskey(newest, r.ram) || r.name > newest[r.ram].name) && (newest[r.ram] = r)
    end
    runs = sort(collect(values(newest)); by = r -> r.ram)
    isempty(runs) && return @warn "no run folder of the tree $TREE in $BASE"
    panels = []
    for r in runs
        push!(panels, time_panel(r.rows, "time against slices, RAM budget $(r.ram) GiB (run $(r.name))"))
    end
    for r in runs
        push!(panels, memory_panel(r.rows, "memory against model peak, RAM budget $(r.ram) GiB"))
    end
    n = length(runs)
    fig = plot(panels...; layout = (2, n), size = (800 * n, 1300), left_margin = 8mm, bottom_margin = 8mm,
               plot_title = "slicing cost of the tree $TREE (mock environment, reuse allocator): one marker shape per dimension set (χenv, χpeps, D)")
    @info "Plot saved: $(save_figure(fig, joinpath(BASE, "slicing_cost_$(TREE).png")))"
    return nothing
end

main()
