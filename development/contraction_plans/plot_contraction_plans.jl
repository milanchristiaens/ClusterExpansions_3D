# The figures of the benchmark of the contraction plans (benchmark_contract_onesite.jl): for every number of cores the time of every plan, and the fastest plans of all numbers of cores together.
# The figures of the checks of the contraction are in checks/contraction/plot_contraction_checks.jl.

include(joinpath(@__DIR__, "tools", "bench_figures.jl"))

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
function make_times_figure(rows, cores)
    isempty(rows) && return nothing
    return panel_figure([plot_bench(rows; deviation = false), plot_bench(rows; deviation = true)]; layout = (1, 2), size = (1700, 640), left_margin = 10mm, bottom_margin = 10mm, top_margin = 4mm,
        plot_title = bench_label(cores), plot_titlefontsize = 12)
end

# The fastest plan of every set for every number of cores (the folders cores_<n>): left its time, right the core hours that the job pays for it
const CORES_STYLES = Dict(4 => ("#2a78d6", :circle), 5 => ("#eda100", :diamond), 16 => ("#1baf7a", :square), 64 => ("#eb6834", :utriangle))     # colour and marker
function make_cores_figure(rows_per_cores)
    all_rows = reduce(vcat, values(rows_per_cores); init = [])
    isempty(all_rows) && return nothing
    order = sort(unique(bench_dims.(all_rows)); by = d -> minimum(r.flops for r in all_rows if bench_dims(r) == d))
    common = (; xlabel = "(χenv, χpeps, D)", xticks = (1:length(order), dims_label.(order)), xlims = (0.5, length(order) + 0.5), yscale = :log10, gridalpha = 0.25, FONTS...)
    paid(c, t) = c * t / 3600
    ylims, yticks = log_time_axis(all_rows)
    costs = [(; times = paid.(c, r.times)) for (c, rows) in rows_per_cores for r in rows]
    yl, yt = log_time_axis(costs)
    pt = plot(; ylabel = "time of the contraction [s]", ylims, yticks, legend = :topleft, title = "time of the fastest plan", common...)
    ph = plot(; ylabel = "core hours of the contraction", ylims = yl, yticks = yt, legend = false, title = "cost", common...)
    for c in sort(collect(keys(rows_per_cores)))
        color, marker = get(CORES_STYLES, c, (:gray, :circle))
        sets = [i for (i, d) in enumerate(order) if any(r -> bench_dims(r) == d, rows_per_cores[c])]
        fastest = [argmin(r -> median_of(r.times), [r for r in rows_per_cores[c] if bench_dims(r) == order[i]]) for i in sets]
        for (p, f) in ((pt, (c, t) -> t), (ph, paid))
            plot!(p, sets, [f(c, median_of(r.times)) for r in fastest]; color, linewidth = 1.5, label = "$c cores, $(job_ram_gib(c)) GiB")
            scatter!(p, [i for (i, r) in zip(sets, fastest) for _ in r.times], [f(c, t) for r in fastest for t in r.times]; color, marker, markersize = 5, markeralpha = 0.7, markerstrokewidth = 0, label = "")
        end
    end
    return panel_figure([pt, ph]; layout = (1, 2), size = (1700, 640), left_margin = 10mm, bottom_margin = 10mm, top_margin = 4mm,
        plot_title = "contract_onesite, the fastest plan on all cores of a job (every point is one repeat, the line is the median)", plot_titlefontsize = 12)
end

folders = filter(f -> occursin(r"^cores_\d+$", f), readdir(joinpath(BENCH_DATA_DIR, "contraction_plans")))
rows_per_cores = Dict(parse(Int, f[7:end]) => rows_of(pooled_rows(f), "reuse") for f in folders)
for (cores, rows) in rows_per_cores
    save_bench_figure(() -> make_times_figure(rows, cores), "cores_$cores", "times_$BENCH_MACHINE")
end
save_bench_figure(() -> make_cores_figure(rows_per_cores), "", "times_against_cores_$BENCH_MACHINE")
