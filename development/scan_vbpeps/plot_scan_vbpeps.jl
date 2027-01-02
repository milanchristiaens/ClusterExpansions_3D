# Figures of the vbPEPS alone, from cheap to precise (submit_scan_vbpeps.sh): every level has its own time evolution (method and D, two or three Δβ) and its own (χenv, χpeps), and is extrapolated to Δβ = 0.
# scan_vbpeps: all levels; precise_vbpeps: only the most precise one; levels_models: the rms difference of the order parameter with QMC of every level (levels.csv), for all models. Both show the observables against β and their difference with the reference (bh_a has none: the most precise level).
# The levels differ in the evolution, the cuts and the vbPEPS at the same time, so the difference between two curves is not the error of one of them alone.

ENV["GKSwstype"] = "nul"

using LinearAlgebra, Plots, Printf
include(joinpath(@__DIR__, "..", "tools", "figures", "save_figure.jl"))
include(joinpath(@__DIR__, "..", "tools", "runs", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "tools", "figures", "extrapolate_dbeta.jl"))
include(joinpath(@__DIR__, "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "reference", "references.jl"))
include(joinpath(@__DIR__, "..", "tools", "runs", "pepo_cost.jl"))
include(joinpath(@__DIR__, "..", "tools", "figures", "beta_figures.jl"))
include(joinpath(@__DIR__, "..", "tools", "figures", "log_axis.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
const PLOT_MODELS = String[]                      # empty: every model with results
const INCLUDE_COMPARE = true                      # also the vbPEPS runs of data/comparing_algorithms
# model => (method, χenv, χpeps) of levels that we leave out. bh_a: with D = 8 the order is too low at the smallest Δβ
const EXCLUDE_LEVELS = Dict("bh_a" => [("bp_beta_D8", 36, 5)])
const MIN_DBETAS = 2                              # a level needs this many Δβ (not for the exact PEPO)
const MIN_POINTS = 3                              # and this many β
const COLOR_SCHEME = :turbo                       # ordered colours, cheap → precise
const COLOR_SPAN = (0.05, 0.95)
const LEGEND_FONTSIZE = 7
const RANGE_FROM = 3                              # the y range of the differences is that of the levels from this one on (cheap → precise)
const RANGE_FROM_MODEL = Dict("xy_h1.5" => 4)     # another one for these models
# the models of levels_models, and how many β a level needs there
const MODEL_ORDER = ["tfim_g2", "tfim_g3.5", "tfim_g4.5", "xxz_d2", "bh_b", "heis_af", "tfim_layer", "xy_h1.5"]
const LEVEL_POINTS = 8
const LEVEL_MARKERS = (:circle, :star5, :pentagon, :star8, :diamond, :utriangle, :square)
# the legend of the thesis version: only D, (χenv, χpeps) and the core hours
thesis_text(l) = replace(l, r"BP\(β\), " => "", r", Δβ = [0-9., ]+, \(" => ", (", " core h" => " c.h.")
default(; markerstrokewidth = 0.3)
# ======================================================================================================================

pepo_method(r) = String(first(split(r.pepo, "_dbeta")))
pepo_dbeta(r) = r.pepo == "exact" ? 0.0 : parse(Float64, last(split(r.pepo, "_dbeta")))
method_text(m, method) = method == "exact" ? "exact PEPO" : base_method(method) == "bp_beta" ? "BP(β), D = $(evolution_D(m, method))" * (m.octant && startswith(method, "bp_beta_bpcut") ? ", BP cut" : "") : method

# One level: the newest row of every Δβ and β, and both observables extrapolated to Δβ = 0 with the rows that converged
function make_level(model, m, rows; show_D_CE = false)
    rows = newest_rows(r -> (r.pepo, round(r.beta; digits = 8)), rows)
    method, dbs, βs = pepo_method(rows[1]), sort(unique(pepo_dbeta.(rows))), sort(unique(r.beta for r in rows))
    exact = method == "exact"
    exact || length(dbs) >= MIN_DBETAS || return nothing
    length(βs) >= MIN_POINTS || return nothing
    order(r) = order_parameter(m, r.obs1, r.obs2)
    second(r) = m.kind in (:ising, :bose_hubbard, :xy_field) ? second_value(m, r) : NaN          # an angle has no extrapolation
    function limit(f, β)
        c = filter(r -> r.beta == β && !crossed(r), rows)
        exact && return isempty(c) ? (; value = NaN, error = NaN) : (; value = f(c[1]), error = NaN)
        return extrapolate_dbeta(pepo_dbeta.(c), f.(c))
    end
    evolution = sum(p -> pepo_core_hours(model, rows[1].D_CE, p, [r.beta for r in rows if r.pepo == p]), unique(r.pepo for r in rows))
    contraction = core_hours(rows)
    steps = exact ? "" : ", Δβ = $(join(dbs, ", "))"
    D_CE = show_D_CE ? ", D_CE = $(rows[1].D_CE)" : ""
    return (; method, D_CE = rows[1].D_CE, dims = dims(rows[1]), dbs, βs, order = [limit(order, β) for β in βs], second = [limit(second, β) for β in βs], evolution, contraction,
            label = "$(method_text(m, method))$D_CE$steps, $(dims(rows[1])): $(cost_label(evolution, contraction))")
end

function figure(model, m, levels, colors, ref, title)
    βs = sort(unique(reduce(vcat, [l.βs for l in levels])))
    X = x_axis(m, βs)
    best = last(levels)
    of_best(f, β) = (i = findfirst(==(β), best.βs); i === nothing ? NaN : getfield(best, f)[i].value)
    ref_second(β) = (i = findfirst(p -> isapprox(p[1], β; atol = 1.0e-9), ref.second); i === nothing ? NaN : ref.second[i][2])
    no_second = ref === nothing || isempty(ref.second)
    zero = Dict(:order => ref === nothing ? β -> of_best(:order, β) : β -> something(ref.value(β), NaN), :second => no_second ? β -> of_best(:second, β) : ref_second)
    error_bar = Dict(:order => ref === nothing ? β -> NaN : ref.error, :second => no_second ? β -> NaN : ref.second_error)
    name = Dict(:order => ref === nothing ? "the most precise level" : ref.label, :second => no_second ? "the most precise level" : ref.label)
    panels = []
    for (f, label) in ((:order, order_label(m)), (:second, second_label(m)))
        any(l -> any(e -> isfinite(e.value), getfield(l, f)), levels) || continue
        p1 = plot(; xlabel = "β", ylabel = label, title = f === :order ? title : "", legend = f === :order ? :topleft : false, legendfontsize = LEGEND_FONTSIZE)
        p2 = plot(; xlabel = "β", ylabel = "$label - $(name[f] == "the most precise level" ? "best" : name[f])", title = "Difference with $(name[f])", legend = false)
        if f === :order && ref !== nothing
            plot!(p1, broken_line(X, reference_line(m, ref, min(βs[1], minimum(m.betas)), βs[end])...)...; color = :black, linewidth = 1.5, label = reference_text(ref))
        elseif f === :second && !no_second
            plot!(p1, broken_line(X, first.(ref.second), last.(ref.second))...; color = :black, linewidth = 1.5, label = "")
        end
        hline!(p2, [0.0]; color = :black, linewidth = 1.5, label = "")
        known = filter(β -> isfinite(error_bar[f](β)), βs)
        isempty(known) || scatter!(p2, X.f.(known), zeros(length(known)); yerror = error_bar[f].(known), color = :black, markershape = :square, markersize = 3, linewidth = 1.5, label = "")
        for (l, color) in zip(levels, colors)
            e = getfield(l, f)
            for (p, shift) in ((p1, zeros(length(l.βs))), (p2, zero[f].(l.βs)))
                ys = [x.value for x in e] .- shift
                plot!(p, broken_line(X, l.βs, ys)...; color, label = "")
                have = findall(isfinite, ys)
                isempty(have) || scatter!(p, X.f.(l.βs[have]), ys[have]; yerror = [isfinite(e[i].error) ? e[i].error : 0.0 for i in have], color, marker = :circle, markersize = 3, label = l.label)
            end
        end
        # the y range of the differences, with the error bars of the reference
        from = min(get(RANGE_FROM_MODEL, model, RANGE_FROM), length(levels))
        shown = [x.value - zero[f](β) for l in levels[from:end] for (β, x) in zip(l.βs, getfield(l, f))]
        lo, hi = extrema(filter(isfinite, vcat(0.0, shown, error_bar[f].(known), -error_bar[f].(known))))
        hi > lo && ylims!(p2, lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
        # room for the legend above the curves
        if f === :order
            top = maximum(e.value for l in levels for e in l.order if isfinite(e.value))
            ylims!(p1, -0.03 * top, top * (1.12 + 0.055 * length(levels)))
        end
        for p in (p1, p2)
            plot!(p; xticks = X.ticks, xlims = X.lims)
            vline!(p, [X.f(m.beta_c)]; color = :gray, linestyle = :dot, label = "")
            X.xbreak === nothing && continue
            vline!(p, [X.xbreak]; color = :gray, linewidth = 0.5, label = "")
            annotate!(p, X.xbreak, ylims(p)[1], text("//", 12, :black))
        end
        append!(panels, (p1, p2))
    end
    n = length(panels) ÷ 2
    return panel_figure(panels; layout = (n, 2), size = (1500, 520n), margin = 5Plots.mm, left_margin = 12Plots.mm)
end

# (model, D_CE, method, (χenv, χpeps)) => the number of the level in levels.csv
function level_numbers()
    fields = [split(l, ',') for l in readlines(joinpath(@__DIR__, "levels.csv")) if !startswith(l, "#") && !startswith(l, "model,") && !isempty(l)]
    return Dict((base_model(f[1]), model_settings(f[1]).D_CE, String(f[3]), Tuple(parse.(Int, split(f[5], '_')))) => parse(Int, f[2]) for f in fields)
end

# The rms of every level for every model: points[model][number of the level]. A line only connects neighbouring models that both have the level
function figure_levels(points)
    models = filter(x -> haskey(points, x), MODEL_ORDER)
    numbers = sort(unique(n for x in models for n in keys(points[x])))
    ylims, yticks = log_axis([v for x in models for v in values(points[x])])
    p = plot(; xlabel = "", ylabel = "rms difference with QMC", yscale = :log10, ylims, yticks, xticks = (eachindex(models), models), xlims = (0.5, length(models) + 0.5), legend = :outerright, legendfontsize = 7)
    for n in numbers
        color = get(cgrad(COLOR_SCHEME), COLOR_SPAN[1] + (COLOR_SPAN[2] - COLOR_SPAN[1]) * (n - 1) / max(maximum(numbers) - 1, 1))
        plot!(p, eachindex(models), [get(points[x], n, NaN) for x in models]; color, marker = LEVEL_MARKERS[n], markersize = 6, label = "level $n")
    end
    return plot!(p; size = (900, 400), margin = 6Plots.mm)
end

# One figure per model: a level may have a larger D_CE than the others, then the legend gives the D_CE of every level
# Returns the rms difference with QMC of the levels of levels.csv that have LEVEL_POINTS β
function plot_model(model, rows, numbers)
    m = model_settings(model)
    skip = get(EXCLUDE_LEVELS, model, Tuple{String, Int, Int}[])
    filter!(r -> !((pepo_method(r), r.chi_env, r.chi_peps) in skip), rows)
    key(r) = (r.D_CE, pepo_method(r), r.chi_env, r.chi_peps)
    show_D_CE = length(unique(r.D_CE for r in rows)) > 1
    levels = [make_level(model, m, filter(r -> key(r) == k, rows); show_D_CE) for k in unique(key.(rows))]
    # from cheap to precise: first the D of the evolution and D_CE, then the vbPEPS
    levels = sort(filter(!isnothing, levels); by = l -> (l.method == "exact" ? 0 : evolution_D(m, l.method), l.D_CE, l.dims[2], l.dims[1]))
    rms_levels = Dict{Int, Float64}()
    isempty(levels) && return rms_levels
    ref, out = model_reference(m), mkpath(model_data_dir("scan_vbpeps", model))
    colors = [get(cgrad(COLOR_SCHEME), x) for x in range(COLOR_SPAN...; length = max(length(levels), 2))]
    title(text) = "$model, $(show_D_CE ? "" : "D_CE = $(levels[end].D_CE), ")$text" * (levels[end].method == "exact" ? "" : ", Δβ → 0")
    length(levels) > 1 && println("saved ", save_figure(figure(model, m, levels, colors, ref, title("VbPEPS")), joinpath(out, "scan_vbpeps.png"); thesis_label = thesis_text))
    println("saved ", save_figure(figure(model, m, levels[end:end], [:crimson], ref, title("VbPEPS")), joinpath(out, "precise_vbpeps.png"); thesis_label = thesis_text))
    println("$model: rms and largest difference of the order parameter with ", ref === nothing ? "the most precise level" : ref.label)
    for l in levels
        zero(β) = ref === nothing ? levels[end].order[something(findfirst(==(β), levels[end].βs), 1)].value : something(ref.value(β), NaN)
        d = filter(isfinite, [e.value - zero(β) for (β, e) in zip(l.βs, l.order)])
        isempty(d) && continue
        rms, n = sqrt(sum(abs2, d) / length(d)), get(numbers, (model, l.D_CE, l.method, l.dims), nothing)
        @printf("  %-90s rms %.1e, largest %+.1e, %d β\n", l.label, rms, d[argmax(abs.(d))], length(d))
        ref === nothing || n === nothing || length(d) < LEVEL_POINTS || (rms_levels[n] = rms)
    end
    return rms_levels
end

function main()
    models = isempty(PLOT_MODELS) ? union(models_with_results("scan_vbpeps"), INCLUDE_COMPARE ? models_with_results("comparing_algorithms") : String[]) : PLOT_MODELS
    numbers, points = level_numbers(), Dict{String, Dict{Int, Float64}}()
    for model in models
        rows = read_results("scan_vbpeps", model)
        # the scan may use every evolution, the comparison only counts with the one of the long runs
        INCLUDE_COMPARE && append!(rows, filter(r -> r.pepo == "exact" || base_method(pepo_method(r)) == "bp_beta", read_results("comparing_algorithms", model)))
        filter!(r -> r.case == "vbpeps_bp" && isfinite(r.obs1), rows)
        try
            x = plot_model(model, rows, numbers)
            isempty(x) || (points[model] = x)
        catch err
            @error "$model: no figure" exception = (err, catch_backtrace())
        end
    end
    count(x -> haskey(points, x), MODEL_ORDER) > 1 && println("saved ", save_figure(figure_levels(points), joinpath(DATA_DIR, "scan_vbpeps", "levels_models.png")))
    return nothing
end

main()
