# The figures of the checks of the contraction: the allocators, the random against a real environment, the number of cores, and the memory of the sliced contraction.
# The first two compare with the times of benchmark_contract_onesite.jl.

include(joinpath(@__DIR__, "..", "..", "contraction_plans", "tools", "bench_figures.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
const SLICING_TREE = "current"      # the results file of this tree, for the budget BENCH_RAM
const GC_COLORS = Dict(1 => :royalblue, 10 => :darkorange)    # colour of a gc_every (any other value gets gray)
const RULE = (baseline = 1.4, factor = 2.7)                   # the memory rule of ONESITE_RAM_RULES (reuse): rss = baseline + factor × model peak
const GIB_PER_CORE = 1.86           # memory of one core: with a larger budget we also pay for the cores that only give memory
const BUDGET_STYLES = [(:solid, :circle), (:dash, :diamond), (:dot, :utriangle)]
# ======================================================================================================================

# ======================================================================================================================
# The same plan in two runs
# ======================================================================================================================
# The rows a of as and b of bs that belong to the same plan
function same_plans(as, bs)
    found = Dict(plan_id(b) => b for b in bs)
    return [(; a, b = found[plan_id(a)]) for a in as if haskey(found, plan_id(a))]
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

# ======================================================================================================================
# The number of cores
# ======================================================================================================================
# The current tree on different numbers of cores, one colour per set and one line style per RAM budget: left the time with the line of a perfect speedup, right the core hours that we pay
function make_cores_figure(rows)
    isempty(rows) && return nothing
    cores = sort(unique(r.blas for r in rows))
    common = (; xlabel = "cores", xscale = :log2, xticks = (cores, string.(cores)), gridalpha = 0.25, FONTS...)
    ylims, yticks = log_time_axis(rows)
    pt = plot(; ylabel = "time of the contraction [s]", yscale = :log10, ylims, yticks, legend = :bottomleft, title = "time (thin: perfect speedup)", common...)
    ph = plot(; ylabel = "core hours (with the cores for the memory)", legend = :topleft, title = "cost", common...)
    paid(r, t) = max(r.blas, ceil(Int, r.ram_gib / GIB_PER_CORE)) * t / 3600
    for (i, d) in enumerate(sort(unique(bench_dims.(rows)))), (b, ram) in enumerate(sort(unique(r.ram_gib for r in rows)))
        rr = sort([r for r in rows if bench_dims(r) == d && r.ram_gib == ram]; by = r -> r.blas)
        isempty(rr) && continue
        c, t = [r.blas for r in rr], [median_of(r.times) for r in rr]
        color, (linestyle, marker) = TREE_KINDS[i].color, BUDGET_STYLES[b]
        plot!(pt, c, t[1] * c[1] ./ c; color, linestyle, linewidth = 0.7, linealpha = 0.6, label = "")
        for (p, f) in ((pt, (r, t) -> t), (ph, paid))
            plot!(p, c, f.(rr, t); color, linestyle, linewidth = 2, label = "($(dims_label(d))), $(fmt_gib(ram)) GiB, $(round(Int, rr[1].slices)) slices")
            scatter!(p, [r.blas for r in rr for _ in r.times], [f(r, t) for r in rr for t in r.times]; color, marker, markersize = 5, markeralpha = 0.7, markerstrokewidth = 0, label = "")
        end
    end
    ylims!(ph, 0, 1.3 * maximum(paid(r, maximum(r.times)) for r in rows))
    return panel_figure([pt, ph]; layout = (1, 2), size = (1500, 600), left_margin = 10mm, bottom_margin = 10mm, top_margin = 4mm,
        plot_title = "contract_onesite, current tree (every point is one repetition, the line is the median)", plot_titlefontsize = 12)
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

# ======================================================================================================================
benchmark = rows_of(pooled_rows("benchmark_contract_onesite"), "reuse")
manual, real_env = rows_of(pooled_rows("check_contraction_allocators"), "manual"), pooled_rows("check_contraction_environment")
save_bench_figure(() -> make_pair_figure(same_plans(benchmark, manual), "reuse", "manual"), "check_contraction_allocators", "allocators_$BENCH_MACHINE")
save_bench_figure(() -> make_pair_figure(same_plans(benchmark, real_env), "mock", "real"), "check_contraction_environment", "mock_vs_real_$BENCH_MACHINE")
save_bench_figure(() -> make_cores_figure(finished_rows("check_contraction_cores")), "check_contraction_cores", "cores_$BENCH_MACHINE")
slicing_path = bench_path("check_contraction_slicing", "results_$(slicing_label(SLICING_TREE, BENCH_RAM)).tsv")
slicing = isfile(slicing_path) ? read_slicing(slicing_path) : []
save_bench_figure(() -> isempty(slicing) ? nothing : memory_panel(slicing, "memory of the sliced contraction, tree $SLICING_TREE"), "check_contraction_slicing", "memory_$SLICING_TREE")
