# Figures of the comparison of the algorithms (run_ctmrg.jl, run_vbpeps.jl): per model and PEPO the order parameter against β, the difference with the reference and the second observable, one curve per case.
# A case is drawn at the dims of its newest run, with the newest row per β; the figure is data/comparing_algorithms/<model>/compare_D<D_CE>_<pepo>.
# The legend gives the core hours of every curve: the evolution of the PEPO, which is the same for all algorithms, plus the contraction (only the contraction when the PEPO is exact).
# When the vbPEPS ran on PEPOs with several Δβ (or at one with BP(β)), it also gets its own figure vbpeps_dbeta_D<D_CE>_<method>: the vbPEPS at every Δβ and the extrapolation to Δβ = 0, without the other algorithms.
# Its differences with QMC have the error bars of the QMC on the zero line.
# The x axis is compressed above the β near the transition (marked with //): the betas_high get XBREAK_SHARE of its width.

ENV["GKSwstype"] = "nul"

using ClusterExpansions: bethe_ising_magnetization
using LinearAlgebra, Plots, Printf
include(joinpath(@__DIR__, "..", "tools", "save_figure.jl"))
include(joinpath(@__DIR__, "..", "tools", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "tools", "extrapolate_dbeta.jl"))
include(joinpath(@__DIR__, "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "reference", "references.jl"))
include(joinpath(@__DIR__, "..", "tools", "pepo_cost.jl"))
include(joinpath(@__DIR__, "..", "tools", "beta_figures.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
const PLOT_MODELS = String[]           # empty: every model with results
# The figures of a model: (D_CE, method of the evolution), default the D_CE of models.jl with bp_beta (tfim_g0: the exact PEPO). Results on other PEPOs (older methods, tests of D_CE and D) get no figure;
# the figure of the vbPEPS at every Δβ is only for bp_beta itself
const FIGURE_PEPOS = Dict("heis_af" => [(4, "bp_beta"), (4, "bp_beta_D10")], "xy_h1.5" => [(3, "bp_beta"), (5, "bp_beta")])
# the cases in the order of the legend: name, label, colour (cases that are not in the list come last)
const CASE_STYLES = [
    ("bp", "BP", :gray), ("svd_P05", "SVD (P = 0.5)", :royalblue), ("svdclass_P05", "SVD (P = 0.5, class)", :firebrick), ("svd_P0", "SVD (P = 0)", :lightskyblue), ("svdclass_P0", "SVD (P = 0, class)", :goldenrod),
    ("oblique", "Oblique", :crimson), ("obliqueclass", "Oblique (P = 0, class)", :darkorange), ("octantleadweighted", "Octant (lead)", :purple), ("octantsigmaweighted", "Octant (sigma)", :teal), ("octantunweighted", "Octant (unw.)", :olive),
    ("octantgeneral", "Octant (general)", :mediumorchid), ("octantfold", "Octant (hybrid)", :deeppink), ("octantfull", "Octant (full cube)", :orangered), ("vbpeps_bp", "VbPEPS", :darkgreen),
]
# for these models the figure of the vbPEPS alone also uses its results on the BP(β) PEPOs of the check of the evolution (submit_check_imaginary_time_evolution.sh)
const CHECK_TASK = "checks/imaginary_time_evolution"
const CHECK_MODELS = ["tfim_layer", "xxz_d2", "xy_h1.5", "bh_b", "heis_af"]
const EXTRA_COLORS = [:gold3, :steelblue, :black, :saddlebrown]
const HIDE_CASES = ["octant", "svd_P0", "svd_P0long", "svdclass_P0", "octantsigmaweighted", "octantunweighted", "bp_DCE5", "bp_DCE6", "bp_DCE7", "bp_DCE8"]
const CASE_DIMS = Dict("octantleadweighted" => (17, 5))       # (χenv, χpeps) of a case instead of the dims of its newest run, when it has rows there
# runs from this name on replace the older rows of these cases completely (they have other β)
const FROM_RUN = Dict(c => "20261202_1500" for c in ("octantunweighted", "octantsigmaweighted", "octantleadweighted"))
# Figures for a talk, in the subfolder steps: the reference alone, then BP, then one more of these cases per figure
const STEPS = Dict("tfim_g0" => ["svd_P05", "oblique", "octantunweighted", "octantsigmaweighted", "octantleadweighted", "vbpeps_bp"])
const LEGEND_FONTSIZE = 7
const DBETA_COLORS = [:darkgreen, :royalblue, :darkorange, :purple, :gray]      # of the vbPEPS at every Δβ, from small to large
default(; markerstrokewidth = 0.3)
# ======================================================================================================================

function case_curve(case, rows, model)
    recent = filter(r -> r.run >= get(FROM_RUN, case, ""), rows)
    isempty(recent) || (rows = recent)
    d = get(CASE_DIMS, case, nothing)
    d in dims.(rows) || (d = dims(rows[argmax([r.run for r in rows])]))
    rows = sort(newest_rows(r -> round(r.beta; digits = 8), filter(r -> dims(r) == d, rows)); by = r -> r.beta)
    k = findfirst(s -> s[1] == case, CASE_STYLES)
    label = (k === nothing ? case : CASE_STYLES[k][2]) * (case == "bp" ? "" : ": ($(d[1]), $(d[2]))") * ", " * cost_label(pepo_core_hours(model, rows[1].D_CE, rows[1].pepo, [r.beta for r in rows]), core_hours(rows))
    return (; case, rows, label, color = k === nothing ? nothing : CASE_STYLES[k][3], order = something(k, length(CASE_STYLES) + 1))
end
function all_curves(rows, model)
    curves = sort([case_curve(c, filter(r -> r.case == c, rows), model) for c in unique(r.case for r in rows)]; by = c -> (c.order, c.case))
    n = 0
    return map(c -> c.color === nothing ? merge(c, (; color = EXTRA_COLORS[mod1(n += 1, end)])) : c, curves)
end

# One figure of these curves; X and lims (the y ranges of the first two panels) are the same for the steps
function figure(m, name, curves, ref, X, lims)
    order(r) = order_parameter(m, r.obs1, r.obs2)
    difference(r) = (v = ref.value(r.beta); v === nothing ? NaN : order(r) - v)
    lo, hi = X.βs[1], X.βs[end]
    p1 = plot(; xlabel = "β", ylabel = order_label(m), title = name, legend = :topleft, legendfontsize = LEGEND_FONTSIZE, ylims = lims[1])
    p2 = ref === nothing ? nothing : plot(; xlabel = "β", ylabel = "$(order_label(m)) - $(ref.label)", title = "Difference with $(ref.label)", legend = false, ylims = lims[2])
    p3 = any(r -> isfinite(second_value(m, r)), r for c in curves for r in c.rows) && !(m.kind === :ising && m.g == 0) ? plot(; xlabel = "β", ylabel = second_label(m), legend = false) : nothing
    if ref !== nothing
        plot!(p1, broken_line(X, reference_line(m, ref, lo, hi)...)...; color = :black, linewidth = 1.5, label = reference_text(ref))
        hline!(p2, [0.0]; color = :black, linewidth = 1.5, label = "")
        p3 === nothing || isempty(ref.second) || plot!(p3, broken_line(X, first.(ref.second), last.(ref.second))...; color = :black, linewidth = 1.5, marker = :diamond, markersize = 3, label = "")
    end
    for c in curves
        βs = [r.beta for r in c.rows]
        style = c.case == "bp" ? (; linestyle = :dash) : (; marker = :circle, markersize = 3)
        for (p, y) in ((p1, order), (p2, difference), (p3, r -> second_value(m, r)))
            p === nothing && continue
            ys = [y(r) for r in c.rows]
            plot!(p, broken_line(X, βs, ys)...; c.color, c.label, style...)
            bad, open = findall(crossed, c.rows), findall(open_marker, c.rows)
            isempty(bad) || scatter!(p, X.f.(βs[bad]), ys[bad]; c.color, markershape = :xcross, markersize = 5, label = "")
            isempty(open) || scatter!(p, X.f.(βs[open]), ys[open]; markershape = :circle, markercolor = :white, markerstrokecolor = c.color, markersize = 5, label = "")
        end
    end
    ps = filter(!isnothing, [p1, p2, p3])
    for p in ps
        vline!(p, [X.f(m.beta_c)]; color = :gray, linestyle = :dot, label = p === p1 ? "βc" : "")
        plot!(p; xticks = X.ticks, xlims = X.lims)
        X.xbreak === nothing && continue
        vline!(p, [X.xbreak]; color = :gray, linewidth = 0.5, label = "")
        annotate!(p, X.xbreak, ylims(p)[1], text("//", 12, :black))
    end
    return panel_figure(ps; layout = (1, length(ps)), size = (700 * length(ps), 520), margin = 5Plots.mm, left_margin = 12Plots.mm)
end

# The order parameter of the SVD projectors without class projectors minus that with them, at the same (χenv, χpeps); only for a model and D_CE with both cases
function plot_class_difference(m, name, curves, X, path)
    plain, class = (findfirst(c -> c.case == s, curves) for s in ("svd_P05", "svdclass_P05"))
    (plain === nothing || class === nothing) && return nothing
    a, b = curves[plain].rows, curves[class].rows
    dims(a[1]) == dims(b[1]) || return nothing
    order(r) = order_parameter(m, r.obs1, r.obs2)
    pairs = [(r, q) for r in a for q in b if isapprox(r.beta, q.beta; atol = 1.0e-9)]
    isempty(pairs) && return nothing
    βs, ys = [r.beta for (r, _) in pairs], [order(r) - order(q) for (r, q) in pairs]
    println("$name, SVD (P = 0.5) at $(dims(a[1])): the order without and with class projectors")
    foreach(((r, q), y) -> @printf("  β %-6g %.6f %.6f  difference %+.1e\n", r.beta, order(r), order(q), y), pairs, ys)
    p = plot(; xlabel = "β", ylabel = "$(order_label(m)): SVD - SVD (class)", title = "$name, $(dims(a[1]))", legend = :topright, xticks = X.ticks, xlims = X.lims)
    hline!(p, [0.0]; color = :black, linewidth = 1.5, label = "")
    plot!(p, broken_line(X, βs, ys)...; color = :royalblue, marker = :circle, markersize = 3, label = "Without - with class projectors")
    vline!(p, [X.f(m.beta_c)]; color = :gray, linestyle = :dot, label = "βc")
    if X.xbreak !== nothing
        vline!(p, [X.xbreak]; color = :gray, linewidth = 0.5, label = "")
        annotate!(p, X.xbreak, ylims(p)[1], text("//", 12, :black))
    end
    println("saved ", save_figure(plot!(p; size = (700, 520), margin = 5Plots.mm), path))
    return nothing
end

function plot_group(model, D, pepo, rows)
    m = model_settings("$(model)_D$D")
    out = model_data_dir("comparing_algorithms", model)
    # only the β of the comparison, in the curves and in the core hours
    haskey(m, :betas_spread) && (rows = filter(r -> any(β -> isapprox(β, r.beta; atol = 1.0e-9), m.betas_spread), rows))
    isempty(rows) && return nothing
    all = all_curves(rows, model)
    # tfim_g0: BP is known in closed form
    if m.kind === :ising && m.g == 0
        βs = collect(range(extrema(r.beta for r in rows)...; length = 200))
        bp = (; case = "bp", label = "BP", color = :gray, order = 0, rows = [(; algorithm = "BP", beta = β, obs1 = bethe_ising_magnetization(β), obs2 = NaN, check = "ok", converged = true, eps_last = 0.0, timed_out = false) for β in βs])
        all = vcat(bp, filter(c -> c.case != "bp", all))
    end
    ref = model_reference(m)
    βs = sort(unique(r.beta for r in rows))
    X = merge(x_axis(m, βs), (; βs))
    range_of(v) = (v = filter(isfinite, v); isempty(v) ? :auto : (pad = 0.05 * (maximum(v) - minimum(v) + 1.0e-3); (minimum(v) - pad, maximum(v) + pad)))
    order(r) = order_parameter(m, r.obs1, r.obs2)
    reference(β) = ref === nothing ? NaN : something(ref.value(β), NaN)
    # the y ranges of the curves in the figure, not of the hidden cases
    # above the curves of the first panel there is room for the legend
    with_legend(y, n) = y === :auto ? y : (y[1], y[2] + 0.055 * (n + 2) * (y[2] - y[1]))
    y_ranges(curves) = (with_legend(range_of(vcat([order(r) for c in curves for r in c.rows], reference.(βs))), length(curves)), ref === nothing ? :auto : range_of([order(r) - reference(r.beta) for c in curves for r in c.rows]))
    name = "$model, D_CE = $D" * (pepo == "exact" ? " (exact)" : ", $(replace(pepo, "_dbeta" => ", Δβ = "))")
    shown = filter(c -> !(c.case in HIDE_CASES), all)
    println("saved ", save_figure(figure(m, name, shown, ref, X, y_ranges(shown)), joinpath(out, "compare_D$(D)_$pepo.png")))
    plot_class_difference(m, name, all, X, joinpath(out, "svd_class_D$(D)_$pepo.png"))
    steps = filter(!isnothing, [findfirst(c -> c.case == s, all) for s in get(STEPS, model, String[])])
    isempty(steps) && return nothing
    mkpath(joinpath(out, "steps"))
    lims = y_ranges(vcat(filter(c -> c.case == "bp", all), all[steps]))
    for k in -1:length(steps)
        curves = k < 0 ? [] : vcat(filter(c -> c.case == "bp", all), all[steps[1:k]])
        println("saved ", save_figure(figure(m, name, curves, ref, X, lims), joinpath(out, "steps", "$(k + 1)_$(k < 0 ? "reference" : k == 0 ? "bp" : all[steps[k]].case)_D$(D)_$pepo.png")))
    end
    return nothing
end

# ----------------------------------------------------------------------------------------------------------------------
# The vbPEPS alone, at every Δβ and extrapolated to Δβ = 0
# ----------------------------------------------------------------------------------------------------------------------
pepo_method(r) = String(first(split(r.pepo, "_dbeta")))
pepo_dbeta(r) = parse(Float64, last(split(r.pepo, "_dbeta")))

function plot_dbeta(model, D, method, rows)
    m = model_settings("$(model)_D$D")
    # the (χenv, χpeps) that we have at the most Δβ
    count_dbeta(d) = length(unique(r.pepo for r in rows if dims(r) == d))
    d = argmax(d -> (count_dbeta(d), count(r -> dims(r) == d, rows)), unique(dims.(rows)))
    count_dbeta(d) > 1 || startswith(method, "bp_beta") || return nothing
    rows = sort(newest_rows(r -> (r.pepo, round(r.beta; digits = 8)), filter(r -> dims(r) == d, rows)); by = r -> (pepo_dbeta(r), r.beta))
    dbs, βs = sort(unique(pepo_dbeta.(rows))), sort(unique(r.beta for r in rows))
    ref, X = model_reference(m), x_axis(m, βs)
    order(r) = order_parameter(m, r.obs1, r.obs2)
    hours_pepo(c) = pepo_core_hours(model, D, c[1].pepo, [r.beta for r in c])
    second(r) = m.kind in (:ising, :bose_hubbard, :xy_field) ? second_value(m, r) : NaN          # an angle has no extrapolation
    at(β) = filter(r -> r.beta == β, rows)
    # a run that did not converge is drawn with a cross, and the extrapolation uses the other Δβ
    good(β) = filter(r -> !crossed(r), at(β))
    extrapolated(f) = [extrapolate_dbeta(pepo_dbeta.(good(β)), f.(good(β))) for β in βs]
    limit = Dict(order => extrapolated(order), second => extrapolated(second))
    # what we subtract: the reference, or without one the extrapolated value
    ref_second(β) = (i = findfirst(p -> isapprox(p[1], β; atol = 1.0e-9), ref.second); i === nothing ? NaN : ref.second[i][2])
    zero_order = ref === nothing ? [e.value for e in limit[order]] : [something(ref.value(β), NaN) for β in βs]
    zero_second = ref === nothing || isempty(ref.second) ? [e.value for e in limit[second]] : ref_second.(βs)
    zero_name = Dict(order => ref === nothing ? "Δβ → 0" : ref.label, second => ref === nothing || isempty(ref.second) ? "Δβ → 0" : ref.label)
    zero_error = Dict(f => zero_name[f] == "Δβ → 0" ? fill(NaN, length(βs)) : (f === order ? ref.error : ref.second_error).(βs) for f in (order, second))
    p1 = plot(; xlabel = "β", ylabel = order_label(m), title = "$model, D_CE = $D, $method, VbPEPS ($(d[1]), $(d[2]))", legend = :bottomright)
    ref === nothing || plot!(p1, broken_line(X, reference_line(m, ref, min(βs[1], minimum(m.betas)), βs[end])...)...; color = :black, linewidth = 1.5, label = reference_text(ref))
    ps = Any[(p1, order, zeros(length(βs)))]
    for (f, z, label) in ((order, zero_order, order_label(m)), (second, zero_second, second_label(m)))
        any(isfinite, z) || continue
        if f === second
            p = plot(; xlabel = "β", ylabel = label, legend = false)
            ref === nothing || isempty(ref.second) || plot!(p, broken_line(X, first.(ref.second), last.(ref.second))...; color = :black, linewidth = 1.5, label = "")
            push!(ps, (p, second, zeros(length(βs))))
        end
        p = plot(; xlabel = "β", ylabel = "$label - $(zero_name[f] == "Δβ → 0" ? "(Δβ → 0)" : zero_name[f])", title = "Difference with $(zero_name[f])", legend = false)
        hline!(p, [0.0]; color = :black, linewidth = 1.5, label = "")
        known = findall(isfinite, zero_error[f])
        isempty(known) || scatter!(p, X.f.(βs[known]), zeros(length(known)); yerror = zero_error[f][known], color = :black, markershape = :square, markersize = 3, linewidth = 1.5, label = "")
        push!(ps, (p, f, z))
    end
    for (p, f, z) in ps
        for (k, db) in enumerate(dbs)
            c = filter(r -> pepo_dbeta(r) == db, rows)
            ys = [f(r) - z[findfirst(==(r.beta), βs)] for r in c]
            color = DBETA_COLORS[mod1(k, end)]
            plot!(p, broken_line(X, [r.beta for r in c], ys)...; color, marker = :circle, markersize = 3, markerstrokewidth = 0, label = "Δβ = $db, " * cost_label(hours_pepo(c), core_hours(c)))
            bad = findall(crossed, c)
            isempty(bad) || scatter!(p, X.f.([r.beta for r in c[bad]]), ys[bad]; color, markershape = :xcross, markersize = 5, label = "")
        end
        e = limit[f]
        have = findall(x -> isfinite(x.value), e)
        isempty(have) || scatter!(p, X.f.(βs[have]), [e[i].value - z[i] for i in have]; yerror = [isfinite(e[i].error) ? e[i].error : 0.0 for i in have], color = :crimson, markershape = :diamond, markersize = 5, label = "Δβ → 0, " * cost_label(sum(db -> hours_pepo(filter(r -> pepo_dbeta(r) == db, rows)), dbs), core_hours(rows)))
        plot!(p; xticks = X.ticks, xlims = X.lims, legendfontsize = LEGEND_FONTSIZE)
        vline!(p, [X.f(m.beta_c)]; color = :gray, linestyle = :dot, label = p === p1 ? "βc" : "")
        X.xbreak === nothing && continue
        vline!(p, [X.xbreak]; color = :gray, linewidth = 0.5, label = "")
        annotate!(p, X.xbreak, ylims(p)[1], text("//", 12, :black))
    end
    panels = first.(ps)
    mkpath(model_data_dir("comparing_algorithms", model))
    println("saved ", save_figure(panel_figure(panels; layout = (length(panels) ÷ 2, 2), size = (1400, 520 * (length(panels) ÷ 2)), margin = 5Plots.mm, left_margin = 12Plots.mm),
                                  joinpath(model_data_dir("comparing_algorithms", model), "vbpeps_dbeta_D$(D)_$method.png")))
    # with one Δβ there is no extrapolation: the table then has the values at that Δβ
    one = length(dbs) == 1
    table = one ? Dict(f => [(; value = f(only(at(β))), error = NaN, ratio = NaN) for β in βs] for f in (order, second)) : limit
    println("$model, D_CE $D, $method, VbPEPS $d, ", one ? "at Δβ = $(dbs[1])" : "extrapolated from Δβ = $(join(dbs, ", ")). ratio: 1 when the error goes as Δβ²")
    @printf("%-8s %10s %9s %7s %10s %9s %10s %9s %7s %10s %9s\n", "β", "order", "error", "ratio", "- ref", "ref error", "second", "error", "ratio", "- ref", "ref error")
    for (i, β) in enumerate(βs)
        a, b = table[order][i], table[second][i]
        diff(f, z) = zero_name[f] == "Δβ → 0" ? NaN : table[f][i].value - z[i]
        @printf("%-8g %10.5f %9.1e %7.2f %+10.5f %9.1e %10.5f %9.1e %7.2f %+10.5f %9.1e\n", β, a.value, a.error, a.ratio, diff(order, zero_order), zero_error[order][i],
                b.value, b.error, b.ratio, diff(second, zero_second), zero_error[second][i])
    end
    return nothing
end

figure_pepos(model) = get(FIGURE_PEPOS, model, (m = model_settings(model); [(m.D_CE, m.exact ? "exact" : "bp_beta")]))

function main()
    models = isempty(PLOT_MODELS) ? union(models_with_results("comparing_algorithms"), intersect(CHECK_MODELS, models_with_results(CHECK_TASK))) : PLOT_MODELS
    isempty(models) && println("no results in $(joinpath(DATA_DIR, "comparing_algorithms"))")
    for model in models
        in_figure(r) = (r.D_CE, pepo_method(r)) in figure_pepos(model)
        rows = filter(r -> isfinite(r.obs1) && in_figure(r), read_results("comparing_algorithms", model))
        check_rows = model in CHECK_MODELS ? filter(r -> isfinite(r.obs1) && in_figure(r), read_results(CHECK_TASK, model)) : []
        vbpeps_rows = vcat(filter(r -> r.case == "vbpeps_bp", rows), check_rows)
        filter!(r -> pepo_method(r) == "bp_beta", vbpeps_rows)
        for (D, method) in sort(unique((r.D_CE, pepo_method(r)) for r in vbpeps_rows))
            try
                plot_dbeta(model, D, method, filter(r -> r.D_CE == D && pepo_method(r) == method, vbpeps_rows))
            catch err
                @error "$model, D_CE $D, $method: no figure of the Δβ" exception = (err, catch_backtrace())
            end
        end
        for (D, pepo) in sort(unique((r.D_CE, r.pepo) for r in rows))
            # a PEPO with only the vbPEPS, while the same method has results at other Δβ, is in the figure above
            same = filter(r -> r.D_CE == D && pepo_method(r) == String(first(split(pepo, "_dbeta"))), rows)
            any(r -> r.pepo == pepo && r.algorithm != "vbPEPS", same) || length(unique(r.pepo for r in same)) == 1 || continue
            try
                plot_group(model, D, pepo, filter(r -> r.D_CE == D && r.pepo == pepo, rows))
            catch err
                @error "$model, D_CE $D, $pepo: no figure" exception = (err, catch_backtrace())
            end
        end
    end
    return nothing
end

main()
