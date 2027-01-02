# Plots of submit_check_imaginary_time_evolution.sh: the order parameter and the second observable of the PEPOs of every method, all contracted with the vbPEPS at one (χenv, χpeps), against β and against Δβ.
# The reference is QMC, so the difference contains the errors of the evolution, of the cut and of the vbPEPS. The PEPO evolved at D_evolve without a cut has all of them but that of the cut:
# the third figure shows the difference with that PEPO, also for the free energy f. The fourth one shows the precision of a method against the time that it needs for the PEPO of one β
# (the evolution and the cuts, not the vbPEPS). The other two show the precision against D_CE, and that of every model.
# With several Δβ the second figure and the table also give the values extrapolated to Δβ = 0.
# A table goes to the terminal.

ENV["GKSwstype"] = "nul"

using Plots
using Printf
include(joinpath(@__DIR__, "..", "..", "tools", "figures", "save_figure.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "figures", "log_axis.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "figures", "beta_figures.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "runs", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "figures", "extrapolate_dbeta.jl"))
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "..", "reference", "references.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
const CHECK = "checks/imaginary_time_evolution"
const PLOT_DIMS = get(ENV, "CE_DIMS", "")              # chienv_chipeps of the figures; empty: the one with the most results
const COLORS = Dict("evolved" => :black, "local" => :royalblue, "once" => :darkorange, "local_bp" => :deepskyblue, "octant" => :red3, "bp_t" => :seagreen, "bp_beta" => :deeppink, "vbpeps" => :purple, "double" => :gray40)
const MARKERS = Dict("evolved" => :hexagon, "local" => :circle, "once" => :rect, "local_bp" => :star5, "octant" => :utriangle, "bp_t" => :pentagon, "bp_beta" => :star8, "vbpeps" => :diamond, "double" => :xcross)
const LABELS = Dict("local" => "Local", "once" => "Once", "local_bp" => "Local + BP", "octant" => "Local + octant", "bp_t" => "BP(t)", "bp_beta" => "BP(β)", "vbpeps" => "Local + boundary PEPS", "double" => "Doubling")
const ORDER = ["evolved", "local", "once", "double", "local_bp", "octant", "bp_t", "bp_beta", "vbpeps"]
# the models in the figure of all models: real PEPOs with cube symmetry, then the layered model, then the model whose PEPO is complex at a larger D_CE. bh_a has no QMC.
const MODEL_ORDER = ["tfim_g2", "tfim_g3.5", "tfim_g4.5", "xxz_d2", "bh_b", "heis_af", "tfim_layer", "xy_h1.5"]
const MODEL_POINTS = 3                                 # the figures of the precision leave out a method with fewer β
const BP_DBETA = Dict("heis_af" => 0.01)             # the Δβ of BP(t) and BP(β) in this check, where it is not that of BP_BETA
const FLOOR = 1.0e-7                                   # smaller differences are drawn at FLOOR
default(; markerstrokewidth = 0.5)
# ======================================================================================================================

# the method and the Δβ of a row, from its column pepo; local at D_evolve is the evolution without a cut
row_method(r, m) = r.D_CE == m.D_evolve && startswith(r.pepo, "local_dbeta") ? "evolved" : String(first(split(r.pepo, "_dbeta")))
row_dbeta(r) = parse(Float64, last(split(r.pepo, "_dbeta")))
bp_dbeta(m) = get(BP_DBETA, m.name, BP_BETA[m.name].dbeta)
# the Δβ at which we compare a method: bp_dbeta for bp_t and bp_beta, that of the model for the others, or the closest one with results
function own_dbeta(m, rows, a)
    dbeta = base_method(a) in ("bp_t", "bp_beta") ? bp_dbeta(m) : m.dbeta
    return argmin(x -> abs(x - dbeta), unique(r.dbeta for r in rows if r.method == a))
end
own_rows(m, rows) = filter(r -> r.dbeta == own_dbeta(m, rows, r.method), rows)
# a method with the D of its evolution behind the name, for example bp_beta_D12, looks like the method itself in another colour
method_D(a) = (D = match(r"_D([0-9]+)$", a); D === nothing ? 0 : parse(Int, D[1]))
method_label(a, m) = a == "evolved" ? "No cut (D $(m.D_evolve))" : get(LABELS, base_method(a), a) * (startswith(a, "bp_beta_bpcut") ? ", BP cut" : "") * (method_D(a) > 0 ? ", D $(method_D(a))" : "")
method_color(a) = method_D(a) > 0 ? [:teal, :sienna, :goldenrod][mod1(method_D(a), 3)] : COLORS[a]
method_order(a) = (findfirst(==(base_method(a)), ORDER), method_D(a))
# the second observable: obs2, but for bh_a and xy_h1.5 obs2 is the order parameter and obs1 the density or Sᶻ
second_is_obs1(m) = m.kind in (:bose_hubbard, :xy_field)
second_observable(m, r) = second_is_obs1(m) ? r.obs1 : r.obs2
second_name(m, rs) = (name = second_is_obs1(m) ? rs[1].obs1_name : rs[1].obs2_name; name == "sx" ? "⟨σˣ⟩" : name)

# (evolve_s, cut_s) of a PEPO at β from the file that make_pepos.jl writes next to it; NaN if we do not have it
function pepo_seconds(m, r)
    path = joinpath(PEPO_DIR, m.name, "D$(r.D_CE)_$(r.pepo)_seconds.csv")
    isfile(path) || return NaN, NaN
    for l in readlines(path)[2:end]
        β, evolve_s, cut_s = parse.(Float64, split(l, ',')[1:3])
        isapprox(β, r.beta; atol = 1.0e-9) && return evolve_s, cut_s
    end
    return NaN, NaN
end

function table_rows(model, m, ref; set = PLOT_DIMS)
    rs = filter(r -> isfinite(r.obs1) && isfinite(r.obs2), read_results(CHECK, model))
    # BP(t) only at the Δβ of bp_dbeta: the rows at other Δβ are from a version without the factor of the last cut
    filter!(r -> row_method(r, m) != "bp_t" || isapprox(row_dbeta(r), bp_dbeta(m)), rs)
    isempty(rs) && return nothing
    dims = ["$(r.chi_env)_$(r.chi_peps)" for r in rs]
    d = isempty(set) ? argmax(d -> count(==(d), dims), unique(dims)) : set
    rs = newest_rows(r -> (row_method(r, m), row_dbeta(r), r.beta, r.D_CE), rs[dims .== d])
    qmc_second(β) = (i = findfirst(p -> isapprox(p[1], β; atol = 1.0e-9), ref.second); i === nothing ? NaN : ref.second[i][2])
    value(x) = x === nothing ? NaN : x
    t = [(; method = row_method(r, m), dbeta = row_dbeta(r), r.D_CE, r.beta, order = order_parameter(m, r.obs1, r.obs2), second = second_observable(m, r), r.f, qmc_order = value(ref.value(r.beta)), qmc_second = qmc_second(r.beta),
            qmc_order_error = ref.error(r.beta), qmc_second_error = ref.second_error(r.beta),
            build_s = sum(pepo_seconds(m, r)), ok = r.converged === true && !occursin("failed", r.check), r.time_s, r.cores, r.check) for r in rs]
    # the difference with the evolved PEPO at the same Δβ
    t = map(t) do r
        e = findfirst(s -> s.method == "evolved" && s.dbeta == r.dbeta && s.beta == r.beta, t)
        diff(k) = e === nothing || r.method == "evolved" ? NaN : r[k] - t[e][k]
        # the cut vbpeps also needs the vbPEPS run on the evolved PEPO
        r.method == "vbpeps" && (r = (; r..., build_s = r.build_s + (e === nothing ? NaN : t[e].time_s)))
        (; r..., cut_order = diff(:order), cut_second = diff(:second), cut_f = diff(:f))
    end
    return (; dims = d, names = second_name(m, rs), rows = sort(t; by = r -> (method_order(r.method), r.D_CE, r.dbeta, r.beta)))
end

# the rows at the D_CE of the model, and those of the evolved PEPO
main_rows(m, t) = (; t..., rows = filter(r -> r.method == "evolved" || r.D_CE == m.D_CE, t.rows))
methods_of(rows) = sort(unique(r.method for r in rows); by = method_order)
style(a) = (; color = method_color(a), marker = MARKERS[base_method(a)], markersize = 4, linestyle = a == "evolved" ? :dash : :solid)

# the finish of a panel against β: βc, and the break before the high β (x_axis)
function beta_axis!(p, X, m)
    vline!(p, [X.f(m.beta_c)]; color = :gray, linestyle = :dot, label = "βc")
    plot!(p; xticks = X.ticks, xlims = X.lims)
    X.xbreak === nothing && return p
    vline!(p, [X.xbreak]; color = :gray, linewidth = 0.5, label = "")
    annotate!(p, X.xbreak, ylims(p)[1], text("//", 12, :black))
    return p
end

function figure_methods(model, m, t)
    rows = own_rows(m, t.rows)
    isempty(rows) && return nothing
    # only the observables that QMC has; the legend is in the last panel
    panels = filter(x -> any(r -> isfinite(r[x[2]]), rows), [(:order, :qmc_order, :qmc_order_error, order_label(m)), (:second, :qmc_second, :qmc_second_error, t.names)])
    isempty(panels) && return nothing
    X = x_axis(m, sort(unique(r.beta for r in rows)))
    ps = Any[]
    for (k, q, dq, name) in panels
        p = plot(; title = "$model, vbPEPS ($(replace(t.dims, "_" => ",")))", xlabel = "β", ylabel = "$name − QMC", legend = k === last(panels)[1] ? :outerright : false, legendfontsize = 7)
        plot!(p, X.f.(collect(extrema(r.beta for r in rows))), [0.0, 0.0]; color = :gray, label = "QMC")
        errors = unique((r.beta, r[dq]) for r in rows if isfinite(r[dq]))
        isempty(errors) || scatter!(p, X.f.(first.(errors)), zeros(length(errors)); yerror = last.(errors), color = :black, markershape = :square, markersize = 3, label = "")
        for a in methods_of(rows)
            c = filter(r -> r.method == a && isfinite(r[q]), rows)
            isempty(c) || plot!(p, broken_line(X, [r.beta for r in c], [r[k] - r[q] for r in c])...; style(a)..., label = "$(method_label(a, m)), Δβ $(own_dbeta(m, rows, a))")
            bad = filter(r -> !r.ok, c)
            isempty(bad) || scatter!(p, X.f.([r.beta for r in bad]), [r[k] - r[q] for r in bad]; marker = :circle, markersize = 8, markercolor = :transparent, markerstrokecolor = method_color(a), label = "")
        end
        push!(ps, beta_axis!(p, X, m))
    end
    length(ps) == 1 && return panel_figure(ps; layout = (1, 1), size = (800, 460), left_margin = 8Plots.mm, bottom_margin = 6Plots.mm)
    return panel_figure(ps; layout = grid(1, 2, widths = [0.42, 0.58]), size = (1200, 460), left_margin = 8Plots.mm, bottom_margin = 6Plots.mm)
end

# The difference with QMC against Δβ², so that the error of the time step is a straight line; the open marker at Δβ = 0 is the extrapolation (extrapolate_dbeta).
# Only the methods with several Δβ, at no more than DBETA_PANELS values of β
const DBETA_PANELS = 4
function figure_dbeta(model, m, t)
    several(r) = length(unique(q.dbeta for q in t.rows if q.beta == r.beta && q.method == r.method)) > 1
    t = (; t..., rows = filter(several, t.rows))
    βs = sort(unique(r.beta for r in t.rows))
    isempty(βs) && return nothing
    βs = βs[unique(round.(Int, range(1, length(βs), length = min(DBETA_PANELS, length(βs)))))]
    dbs = sort(unique(r.dbeta for r in t.rows))
    ps = Any[]
    for (k, q, dq, name) in ((:order, :qmc_order, :qmc_order_error, order_label(m)), (:second, :qmc_second, :qmc_second_error, t.names)), (j, β) in enumerate(βs)
        p = plot(; title = k === :order ? "$model, β $β" : "", xlabel = k === :order ? "" : "Δβ (the axis is Δβ²)", ylabel = j == 1 ? "$name − QMC" : "", xticks = ([0; dbs .^ 2], ["0"; [db^2 < 0.1 * maximum(dbs)^2 ? "" : string(db) for db in dbs]]), legend = k === :order && j == length(βs) ? :outerright : false, legendfontsize = 7)
        δ = first(r[dq] for r in t.rows if r.beta == β)
        plot!(p, [0.0, maximum(dbs)^2], [0.0, 0.0]; ribbon = isfinite(δ) ? δ : 0.0, fillalpha = 0.2, color = :gray, linestyle = :dot, label = "QMC and its error")
        for a in methods_of(t.rows)
            c = filter(r -> r.method == a && r.beta == β, t.rows)
            isempty(c) && continue
            plot!(p, [r.dbeta^2 for r in c], [r[k] - r[q] for r in c]; style(a)..., label = method_label(a, m))
            e = extrapolate_dbeta([r.dbeta for r in c], [r[k] for r in c])
            isfinite(e.value) || continue
            plot!(p, [0.0, c[1].dbeta^2], [e.value - c[1][q], c[1][k] - c[1][q]]; color = method_color(a), linestyle = :dash, label = "")
            scatter!(p, [0.0], [e.value - c[1][q]]; marker = MARKERS[base_method(a)], markersize = 6, markercolor = :white, markerstrokecolor = method_color(a), markerstrokewidth = 1.5, label = "")
        end
        push!(ps, p)
    end
    return panel_figure(ps; layout = (2, length(βs)), size = (520 * length(βs) + 120, 720), left_margin = 8Plots.mm, bottom_margin = 5Plots.mm)
end

function figure_cut(model, m, t)
    rows = filter(r -> isapprox(r.dbeta, m.dbeta) && isfinite(r.cut_order), t.rows)
    isempty(rows) && return nothing
    X = x_axis(m, sort(unique(r.beta for r in rows)))
    ps = map(((:cut_order, order_label(m)), (:cut_second, t.names), (:cut_f, "f"))) do (k, name)
        ylims, yticks = log_axis([max(abs(r[k]), FLOOR) for r in rows])
        p = plot(; title = "$model, Δβ $(m.dbeta)", xlabel = "β", ylabel = "|difference with no cut|, $name", yscale = :log10, ylims, yticks, legend = k === :cut_f ? :outerright : false, legendfontsize = 7)
        for a in methods_of(rows)
            c = filter(r -> r.method == a, rows)
            plot!(p, broken_line(X, [r.beta for r in c], [max(abs(r[k]), FLOOR) for r in c])...; style(a)..., label = method_label(a, m))
        end
        beta_axis!(p, X, m)
    end
    return panel_figure(ps; layout = grid(1, 3, widths = [0.3, 0.3, 0.4]), size = (1500, 440), left_margin = 8Plots.mm, bottom_margin = 6Plots.mm)
end

# The precision of method a at one Δβ and the β of βs: the rms difference with QMC of both observables, and the mean time for the PEPO of one β; nothing if a β is missing
function precision(rows, a, dbeta, βs)
    c = [r for β in βs for r in rows if r.method == a && r.dbeta == dbeta && r.beta == β]
    length(c) == length(βs) || return nothing
    e = [x for r in c for x in (r.order - r.qmc_order, r.second - r.qmc_second) if isfinite(x)]
    return (; a, dbeta, n = length(e), rms = isempty(e) ? NaN : sqrt(sum(abs2, e) / length(e)), build_s = sum(r.build_s for r in c) / length(c))
end

# precision against time: left every method at its own Δβ (without the other D of the evolution); right, when a method has several Δβ, all of them. Every panel uses the β that all its points have (a point with fewer than MODEL_POINTS β is left out)
function figure_time(model, m, t)
    βs(a, db) = unique(r.beta for r in t.rows if r.method == a && r.dbeta == db && isfinite(r.build_s))
    points(dbs) = filter(x -> length(βs(x...)) >= MODEL_POINTS, [(a, db) for a in methods_of(t.rows) for db in dbs(a)])
    all_dbetas(a) = sort(unique(r.dbeta for r in t.rows if r.method == a))
    common(x) = isempty(x) ? Float64[] : sort(intersect((βs(y...) for y in x)...))
    lists = Any[(nothing, common(points(a -> method_D(a) == 0 ? [own_dbeta(m, t.rows, a)] : [])))]
    any(a -> length(all_dbetas(a)) > 1, methods_of(t.rows)) && push!(lists, (sort(unique(r.dbeta for r in t.rows)), common(points(all_dbetas))))
    filter!(x -> !isempty(x[2]), lists)
    isempty(lists) && return nothing
    ps = map(lists) do (list, βl)
        p = plot(; title = "$model, $(list === nothing ? "every method at its Δβ" : "all Δβ"), $(length(βl)) β from $(βl[1]) to $(βl[end])", xlabel = "time for the PEPO of one β (s)", ylabel = "rms difference with QMC", xscale = :log10, yscale = :log10,
                 legend = :outerright, legendfontsize = 7, titlefontsize = 10)
        shown = []
        for a in methods_of(t.rows)
            c = [x for db in something(list, method_D(a) == 0 ? [own_dbeta(m, t.rows, a)] : []) for x in (precision(t.rows, a, db, βl),) if x !== nothing && isfinite(x.rms) && isfinite(x.build_s) && x.build_s > 0]
            isempty(c) && continue
            plot!(p, [x.build_s for x in c], [x.rms for x in c]; style(a)..., markersize = 6, label = method_label(a, m))
            list === nothing || annotate!(p, [(x.build_s, x.rms, text(" $(x.dbeta)", 6, :left, :bottom)) for x in c])
            append!(shown, c)
        end
        (xlims, xticks), (ylims, yticks) = log_axis([x.build_s for x in shown]), log_axis([x.rms for x in shown])
        plot!(p; xlims, xticks, ylims, yticks)
        p
    end
    any(p -> length(p.series_list) > 0, ps) || return nothing
    return panel_figure(ps; layout = (1, length(ps)), size = (720 * length(ps), 480), left_margin = 8Plots.mm, bottom_margin = 6Plots.mm)
end

# the difference with QMC against D_CE, for the methods and β with more than one D_CE
function figure_dce(model, m, t)
    rows = filter(r -> r.method != "evolved", own_rows(m, t.rows))
    several = filter(k -> length(unique(r.D_CE for r in rows if (r.method, r.beta) == k)) > 1, sort(unique((r.method, r.beta) for r in rows)))
    isempty(several) && return nothing
    ps = map(((:order, :qmc_order, order_label(m)), (:second, :qmc_second, t.names))) do (k, q, name)
        p = plot(; title = "$model", xlabel = "D_CE", ylabel = "$name − QMC", xticks = sort(unique(r.D_CE for r in rows)), legend = k === :second ? :outerright : false, legendfontsize = 7)
        hline!(p, [0.0]; color = :gray, linestyle = :dot, label = "QMC")
        for (i, (a, β)) in enumerate(several)
            c = sort(filter(r -> (r.method, r.beta) == (a, β) && isfinite(r[q]), rows); by = r -> r.D_CE)
            isempty(c) || plot!(p, [r.D_CE for r in c], [r[k] - r[q] for r in c]; color = i, marker = MARKERS[base_method(a)], label = "$(method_label(a, m)), β $β")
        end
        p
    end
    return panel_figure(ps; layout = grid(1, 2, widths = [0.42, 0.58]), size = (1200, 460), left_margin = 8Plots.mm, bottom_margin = 6Plots.mm)
end

# the rms difference with QMC of every method for every model: every method with its largest (χenv, χpeps) that has MODEL_POINTS β, and there the β that all methods have
# (all its own β, when they have fewer than MODEL_POINTS in common). all: model => (settings, reference)
function model_precision(model, m, ref)
    sets = unique("$(r.chi_env)_$(r.chi_peps)" for r in read_results(CHECK, model) if isfinite(r.obs1))
    best = Dict{String, Any}()
    for d in sort(sets; by = d -> reverse(parse.(Int, split(d, '_'))))
        rows = filter(r -> r.method != "evolved" && method_D(r.method) == 0, own_rows(m, main_rows(m, table_rows(model, m, ref; set = d)).rows))
        βs = Dict(a => [r.beta for r in rows if r.method == a && isfinite(r.qmc_order)] for a in unique(r.method for r in rows))
        filter!(x -> length(x[2]) >= MODEL_POINTS, βs)
        isempty(βs) && continue
        common = intersect(values(βs)...)
        for (a, own) in βs
            best[a] = precision(rows, a, own_dbeta(m, rows, a), length(common) >= MODEL_POINTS ? common : own)
        end
    end
    return best
end
function figure_models(all)
    points = [model_precision(model, m, ref) for (model, (m, ref)) in all]
    ylims, yticks = log_axis([x.rms for point in points for x in values(point)])
    p = plot(; xlabel = "", ylabel = "rms difference with QMC", yscale = :log10, ylims, yticks, xticks = (eachindex(all), first.(all)), xlims = (0.5, length(all) + 0.5), legend = :outerright, legendfontsize = 7)
    for a in sort(unique(reduce(vcat, collect.(keys.(points)))); by = method_order)
        c = [(i, x[a].rms) for (i, x) in enumerate(points) if haskey(x, a) && isfinite(x[a].rms)]
        isempty(c) || plot!(p, first.(c), last.(c); style(a)..., markersize = 6, label = method_label(a, nothing))
    end
    return plot!(p; size = (1050, 460), left_margin = 8Plots.mm, bottom_margin = 6Plots.mm)
end

function main()
    all = Pair{String, Any}[]
    for model in models_with_results(CHECK)
        m, dir = evolution_settings(model), model_data_dir(CHECK, model)
        ref = model_reference(m)
        ref === nothing && (ref = (; value = β -> nothing, second = Tuple{Float64, Float64}[], error = β -> NaN, second_error = β -> NaN))
        t = table_rows(model, m, ref)
        t === nothing && continue
        println("\n$model, vbPEPS (χenv, χpeps) = ($(replace(t.dims, "_" => ", "))): $(order_label(m)) and $(t.names), minus QMC and minus the PEPO without a cut")
        @printf("%-12s %-4s %-7s %-5s %9s %9s %9s %9s %9s %9s %9s %8s  %s\n", "method", "D_CE", "Δβ", "β", "order", "- QMC", "- no cut", "second", "- QMC", "- no cut", "f - no cut", "core h", "check")
        for r in t.rows
            eo, es, h = r.order - r.qmc_order, r.second - r.qmc_second, r.time_s * r.cores / 3600
            @printf("%-12s %-4d %-7g %-5g %9.5f %+9.5f %+9.5f %9.5f %+9.5f %+9.5f %+9.1e %8.2f  %s\n", r.method, r.D_CE, r.dbeta, r.beta, r.order, eo, r.cut_order, r.second, es, r.cut_second, r.cut_f, h, first(split(r.check, ';')))
        end
        every_D, t = t, main_rows(m, t)
        push!(all, model => (m, ref))
        println("rms difference with QMC of both observables and the mean time for the PEPO of one β:")
        for db in sort(unique(r.dbeta for r in t.rows)), a in methods_of(t.rows)
            βs = sort(unique(r.beta for r in t.rows if r.method == a && r.dbeta == db))
            isempty(βs) && continue
            x = precision(t.rows, a, db, βs)
            @printf("  Δβ %-7g %-12s rms %.1e (%d values, β %s), %.1f s\n", db, a, x.rms, x.n, join(βs, " "), x.build_s)
        end
        println("extrapolated to Δβ = 0, minus QMC (ratio: 1 when the error goes as Δβ²):")
        for a in methods_of(t.rows), β in sort(unique(r.beta for r in t.rows if r.method == a))
            c = filter(r -> r.method == a && r.beta == β, t.rows)
            e, f = extrapolate_dbeta([r.dbeta for r in c], [r.order for r in c]), extrapolate_dbeta([r.dbeta for r in c], [r.second for r in c])
            isfinite(f.value) && @printf("  %-12s β %-5g order %.5f %+.5f (ratio %.2f), second %.5f %+.5f (ratio %.2f)\n", a, β, e.value, e.value - c[1].qmc_order, e.ratio, f.value, f.value - c[1].qmc_second, f.ratio)
        end
        for (name, fig) in (("", figure_methods(model, m, t)), ("_dbeta", figure_dbeta(model, m, t)), ("_cut", figure_cut(model, m, t)), ("_time", figure_time(model, m, t)), ("_dce", figure_dce(model, m, every_D)))
            fig === nothing || println("saved $(save_figure(fig, joinpath(dir, "time_evolution$name.png")))")
        end
    end
    length(all) > 1 && println("saved $(save_figure(figure_models([x for name in MODEL_ORDER for x in all if x[1] == name]), joinpath(DATA_DIR, split(CHECK, '/')..., "time_evolution_models.png")))")
    return nothing
end

main()
