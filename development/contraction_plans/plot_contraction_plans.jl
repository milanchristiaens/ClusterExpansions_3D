# The figure of the benchmark of the contraction plans (benchmark_contract_onesite.jl): the time of every plan.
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
function make_times_figure(rows)
    isempty(rows) && return nothing
    return panel_figure([plot_bench(rows; deviation = false), plot_bench(rows; deviation = true)]; layout = (1, 2), size = (1700, 640), left_margin = 10mm, bottom_margin = 10mm, top_margin = 4mm,
        plot_title = bench_label(), plot_titlefontsize = 12)
end

save_bench_figure(() -> make_times_figure(rows_of(pooled_rows("benchmark_contract_onesite"), "reuse")), "benchmark_contract_onesite", "times_$BENCH_MACHINE")
