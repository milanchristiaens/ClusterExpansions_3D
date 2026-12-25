# Plots of check_imaginary_time_evolution.jl. Per model: the BP value of the order parameter against β with its error and that of the second observable (one column per D_CE, one colour per method),
# the same errors in one panel per observable (one colour per D_CE), the error against Δβ, and the errors with BP next to those with the octant (_octant).
# All errors are differences with the reference (D_REF of the check, smallest Δβ) in the same contraction.
# The figures of a model are in the folder of the model. A table with the rms errors goes to summary.csv and the terminal, with one score per method: the rms error of both observables together. We choose PEPO_CHOICE in models.jl from the
# scores with the octant. The figure time_evolution_weights shows the score against the weight of trace for all models, with BP and with the octant.

ENV["GKSwstype"] = "nul"

using Plots
using Printf
include(joinpath(@__DIR__, "..", "..", "tools", "save_figure.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "models.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
const CHECK = "checks/check_imaginary_time_evolution"
const OUT_DIR = joinpath(DATA_DIR, "checks", "check_imaginary_time_evolution")
const HIDE_METHODS = String[]                          # methods we leave out of the figures
const PLOT_DBETA = Dict{String, Float64}()             # Δβ of the figures against β, for example "tfim_g2" => 0.0025 (otherwise the dbeta of the model)
const COLORS = Dict("step" => :royalblue, "once" => :darkorange, "trace" => :darkgreen, "uniform" => :deepskyblue, "octant" => :red3, "steptrace" => :limegreen, "double" => :gray40)
const WEIGHT_COLORS = [:gold3, :hotpink, :purple, :crimson, :saddlebrown]   # trace with another weight, in the order of the weights
const MARKERS = Dict("step" => :circle, "once" => :rect, "trace" => :diamond, "uniform" => :star5, "octant" => :utriangle, "steptrace" => :hexagon, "double" => :xcross)
const LABELS = Dict("step" => "Every step", "once" => "Once", "trace" => "BP Tr(O)", "uniform" => "BP Tr(O), uniform response", "octant" => "Octant environment", "steptrace" => "BP Tr(O), every step", "double" => "Doubling")
const FLOOR = 1.0e-7                                   # smaller errors are drawn at FLOOR
default(; markerstrokewidth = 0.5)
# ======================================================================================================================

function read_rows(path)
    lines = readlines(path)
    names = Symbol.(split(lines[1], ','))
    return [Dict(zip(names, split(l, ','; limit = length(names)))) for l in lines[2:end] if !isempty(strip(l)) && l != lines[1]]
end
num(r, k) = parse(Float64, r[k])
err(r, k, ref) = max(abs(num(r, k) - num(r, ref)), FLOOR)
method_label(a) = base_method(a) in ("trace", "uniform", "steptrace") ? "$(LABELS[base_method(a)]), w $(trace_weight(a))" : LABELS[a]
method_marker(a) = MARKERS[base_method(a)]
# a colour per method, and for trace with another weight than TRACE_WEIGHT one per weight
function method_color(a, methods)
    (base_method(a) == a || base_method(a) == "uniform") && return COLORS[base_method(a)]
    others = sort(filter(b -> base_method(b) != b && base_method(b) != "uniform", methods); by = trace_weight)
    return WEIGHT_COLORS[mod1(findfirst(==(a), others), length(WEIGHT_COLORS))]
end
# the methods of a list of rows, in the order of PEPO_METHODS and then of the weight
sorted_methods(rs) = sort(unique(r[:method] for r in rs if base_method(r[:method]) in PEPO_METHODS); by = a -> (findfirst(==(base_method(a)), PEPO_METHODS), trace_weight(a)))
rms(v) = isempty(v) ? NaN : sqrt(sum(abs2, v) / length(v))
good(r) = isfinite(num(r, :order)) && isfinite(num(r, :ref_order))

# the newest row of every (method, D_CE, Δβ, β, contraction) of a model
function newest(rows)
    best = Dict{Any, Any}()
    for r in rows
        k = (r[:method], r[:D_CE], r[:dbeta], r[:beta], r[:contraction])
        (!haskey(best, k) || r[:run] >= best[k][:run]) && (best[k] = r)
    end
    return collect(values(best))
end

select(rs; method, D, dbeta, contraction = "BP") = sort(filter(r -> r[:contraction] == contraction && r[:method] == method && parse(Int, r[:D_CE]) == D && isapprox(num(r, :dbeta), dbeta), rs); by = r -> num(r, :beta))
# the rows of the reference (its D_CE column is D_REF)
reference(rs) = sort(filter(r -> r[:contraction] == "BP" && r[:method] == "reference", rs); by = r -> num(r, :beta))
second_label(rs) = (n = rs[1][:second_name]; n == "sx" ? "⟨σˣ⟩" : n == "n" ? "⟨n⟩" : n == "Sz" ? "|⟨Sᶻ⟩|" : "part ⊥ to the field")

# a line of errors; in black crosses: β without a value (the cut broke a symmetry, or BP did not converge)
function error_line!(p, c, k, ref; label, kw...)
    ok, bad = filter(good, c), filter(!good, c)
    isempty(ok) || plot!(p, num.(ok, :beta), err.(ok, k, ref); label, markersize = 3, kw...)
    isempty(bad) || scatter!(p, num.(bad, :beta), fill(1.0, length(bad)); markershape = :xcross, color = kw[:color], markersize = 4, label = isempty(ok) ? "$label (no value)" : "")
    return p
end

function figure_methods(model, rs, m, methods, Ds, dbeta)
    panels = Matrix{Any}(undef, 3, length(Ds))
    ref = reference(rs)
    evolved = select(rs; method = "evolved", D = m.D_evolve, dbeta)
    for (j, D) in enumerate(Ds)
        p1 = plot(; title = "$model, D_CE $D, Δβ $dbeta", ylabel = j == 1 ? "order parameter (BP)" : "", legend = j == length(Ds) ? :bottomright : false, legendfontsize = 6)
        plot!(p1, num.(ref, :beta), num.(ref, :order); color = :black, linewidth = 2, label = "Reference (D $(ref[1][:D_CE]), Δβ $(ref[1][:dbeta]))")
        p2 = plot(; ylabel = j == 1 ? "|error|, order parameter" : "", yscale = :log10, legend = false)
        p3 = plot(; ylabel = j == 1 ? "|error|, $(second_label(rs))" : "", xlabel = "β", yscale = :log10, legend = false)
        # the evolution at D_evolve before any cut
        error_line!(p2, evolved, :order, :ref_order; color = :black, linestyle = :dash, marker = :none, label = "")
        error_line!(p3, evolved, :second, :ref_second; color = :black, linestyle = :dash, marker = :none, label = "")
        plot!(p1, [NaN], [NaN]; color = :black, linestyle = :dash, label = "Evolved at D $(m.D_evolve), no cut (errors)")
        for a in methods
            c = select(rs; method = a, D, dbeta)
            isempty(c) && continue
            ok = filter(good, c)
            isempty(ok) || plot!(p1, num.(ok, :beta), num.(ok, :order); color = method_color(a, methods), marker = method_marker(a), markersize = 3, label = method_label(a))
            error_line!(p2, c, :order, :ref_order; color = method_color(a, methods), marker = method_marker(a), label = "")
            error_line!(p3, c, :second, :ref_second; color = method_color(a, methods), marker = method_marker(a), label = "")
        end
        foreach(p -> vline!(p, [m.beta_c]; color = :gray, linestyle = :dot, label = ""), (p1, p2, p3))
        panels[:, j] .= (p1, p2, p3)
    end
    return panel_figure(vec(permutedims(panels)); layout = (3, length(Ds)), size = (480 * length(Ds), 1000), left_margin = 8Plots.mm, bottom_margin = 4Plots.mm)
end

function figure_all(model, rs, m, methods, Ds, dbeta)
    ps = map(((:order, :ref_order, "order parameter"), (:second, :ref_second, second_label(rs)))) do (k, ref, name)
        p = plot(; title = "$model, Δβ $dbeta, reference D $(reference(rs)[1][:D_CE])", xlabel = "β", ylabel = "|error|, $name", yscale = :log10, legend = k === :second ? :outerright : false, legendfontsize = 6)
        for (i, D) in enumerate(Ds), a in methods
            c = select(rs; method = a, D, dbeta)
            isempty(c) || error_line!(p, c, k, ref; color = i, marker = method_marker(a), linestyle = a == "step" ? :solid : a == "double" ? :dot : :dash, label = "$(method_label(a)), D $D")
        end
        vline!(p, [m.beta_c]; color = :gray, linestyle = :dot, label = "βc")
    end
    return panel_figure(ps; layout = grid(1, 2, widths = [0.42, 0.58]), size = (1400, 560), left_margin = 8Plots.mm, bottom_margin = 6Plots.mm)
end

function figure_dbeta(model, rs, m, methods, Ds)
    dbs = sort(unique(num.(rs, :dbeta)))
    length(dbs) > 1 || return nothing
    ps = Any[]
    for (k, ref, name) in ((:order, :ref_order, "order parameter"), (:second, :ref_second, second_label(rs))), (j, D) in enumerate(Ds)
        p = plot(; title = k === :order ? "$model, D_CE $D" : "", xlabel = k === :order ? "" : "Δβ", ylabel = j == 1 ? "rms error, $name" : "", xscale = :log10, yscale = :log10,
                 xticks = (dbs, string.(dbs)), legend = k === :order && j == length(Ds) ? :bottomright : false, legendfontsize = 6)
        for a in vcat("evolved", methods)
            e = [(c = filter(good, select(rs; method = a, D = a == "evolved" ? m.D_evolve : D, dbeta = db)); isempty(c) ? NaN : max(rms(num.(c, k) .- num.(c, ref)), FLOOR)) for db in dbs]
            any(isfinite, e) || continue
            plot!(p, dbs, e; color = a == "evolved" ? :black : method_color(a, methods), marker = a == "evolved" ? :none : method_marker(a), markersize = 4, linestyle = a == "evolved" ? :dash : :solid,
                  label = a == "evolved" ? "Evolved at D $(m.D_evolve), no cut" : method_label(a))
        end
        push!(ps, p)
    end
    return panel_figure(ps; layout = (2, length(Ds)), size = (480 * length(Ds), 760), left_margin = 8Plots.mm, bottom_margin = 4Plots.mm)
end

# per method |error| of the order parameter at the β of the octant: open markers BP, filled markers the octant
function figure_octant(model, rs, methods, Ds, dbeta)
    any(r[:contraction] == "octant" for r in rs) || return nothing
    βs = sort(unique(num(r, :beta) for r in rs if r[:contraction] == "octant"))
    ps = map(enumerate(Ds)) do (j, D)
        p = plot(; title = "$model, D_CE $D, Δβ $dbeta", ylabel = j == 1 ? "|error|, order parameter" : "", yscale = :log10, xticks = (eachindex(methods), methods), xrotation = 40,
                 xlims = (0.5, length(methods) + 0.5), legend = j == length(Ds) ? :outerright : false, legendfontsize = 6)
        for (k, β) in enumerate(βs), contraction in ("BP", "octant")
            pts = [(i + 0.15 * (k - (length(βs) + 1) / 2), err(r, :order, :ref_order)) for (i, a) in enumerate(methods) for r in select(rs; method = a, D, dbeta, contraction) if num(r, :beta) == β && good(r)]
            isempty(pts) || scatter!(p, first.(pts), last.(pts); markershape = :circle, markersize = 5, markercolor = contraction == "BP" ? :white : k, markerstrokecolor = k, label = "β $β, $contraction")
        end
        p
    end
    return panel_figure(ps; layout = grid(1, length(Ds)), size = (520 * length(Ds) + 80, 460), left_margin = 8Plots.mm, bottom_margin = 10Plots.mm)
end

# the score of trace against its weight: one curve per model, one column per D_CE, BP above and the octant below (for the dbeta of the model)
function figure_weights(scores)
    c = filter(t -> base_method(t.a) == "trace" && isapprox(t.db, t.dbeta) && t.failed == 0 && isfinite(t.score), scores)
    Ds = filter(D -> length(unique(trace_weight(t.a) for t in c if t.D == D)) > 1, sort(unique(t.D for t in c)))
    isempty(Ds) && return nothing
    models = sort(unique(t.model for t in c))
    ps = Any[]
    for contraction in ("BP", "octant"), (j, D) in enumerate(Ds)
        p = plot(; title = "$contraction, D_CE $D", xlabel = contraction == "octant" ? "weight w" : "", ylabel = j == 1 ? "rms error of both observables" : "", xscale = :log10, yscale = :log10,
                 legend = contraction == "BP" && j == length(Ds) ? :outerright : false, legendfontsize = 6)
        for (i, model) in enumerate(models)
            t = sort(filter(t -> t.contraction == contraction && t.D == D && t.model == model, c); by = t -> trace_weight(t.a))
            curve = length(t) > 1 ? ([trace_weight(x.a) for x in t], [max(x.score, FLOOR) for x in t]) : ([NaN], [NaN])   # NaN: only in the legend
            plot!(p, curve...; color = i, marker = :circle, markersize = 4, label = model)
        end
        ys = [max(x.score, FLOOR) for x in c if x.contraction == contraction && x.D == D]
        if !isempty(ys)
            lo, hi = minimum(ys) / 1.3, maximum(ys) * 1.3
            ticks = filter(y -> lo <= y <= hi, [a * 10.0^k for k in -8:1 for a in (1, 2, 5)])
            plot!(p; ylims = (lo, hi), yticks = (ticks, [@sprintf("%g", y) for y in ticks]))
        end
        push!(ps, p)
    end
    return panel_figure(ps; layout = (2, length(Ds)), size = (560 * length(Ds) + 100, 800), left_margin = 8Plots.mm, bottom_margin = 5Plots.mm)
end

function main()
    scores = Any[]
    open(joinpath(OUT_DIR, "summary.csv"), "w") do io
        println(io, "model,contraction,D_CE,dbeta,method,score,rms_order,max_order,rms_second,points,failed")
        for model in models_with_results(CHECK)
            m = model_settings(model)
            rs = newest(read_rows(joinpath(model_data_dir(CHECK, model), "results.csv")))
            methods = filter(a -> !(a in HIDE_METHODS), sorted_methods(rs))
            Ds = sort(unique(parse(Int, r[:D_CE]) for r in rs if !(r[:method] in ("reference", "evolved"))))
            dbeta = get(PLOT_DBETA, model, m.dbeta)
            evolved = select(rs; method = "evolved", D = m.D_evolve, dbeta = minimum(num.(rs, :dbeta)))
            println("\n$model: evolution at D $(m.D_evolve) against the reference at D $(reference(rs)[1][:D_CE]), smallest Δβ: rms error $(@sprintf("%.1e", rms(num.(evolved, :order) .- num.(evolved, :ref_order))))")
            println("$model: score = rms error of both observables (order parameter / second observable), best first")
            for contraction in ("BP", "octant"), D in Ds, db in sort(unique(num.(rs, :dbeta)))
                table = Any[]
                for a in methods
                    c = select(rs; method = a, D, dbeta = db, contraction)
                    isempty(c) && continue
                    ok = filter(good, c)
                    eo, es = num.(ok, :order) .- num.(ok, :ref_order), num.(ok, :second) .- num.(ok, :ref_second)
                    push!(table, (; a, score = rms(vcat(eo, es)), o = rms(eo), s = rms(es), failed = length(c) - length(ok)))
                    push!(scores, (; model, contraction, D, db, m.dbeta, a, score = rms(vcat(eo, es)), failed = length(c) - length(ok)))
                    println(io, join((model, contraction, D, db, a, rms(vcat(eo, es)), rms(eo), isempty(eo) ? NaN : maximum(abs, eo), rms(es), length(ok), length(c) - length(ok)), ","))
                end
                isempty(table) && continue
                sort!(table; by = t -> (t.failed > 0, isnan(t.score) ? Inf : t.score))
                @printf("  %-6s D_CE %d, Δβ %-7g %s\n", contraction, D, db, join([@sprintf("%s %.1e (%.1e/%.1e)%s", t.a, t.score, t.o, t.s, t.failed > 0 ? " ($(t.failed) failed)" : "") for t in table], ", "))
            end
            for (name, fig) in (("", figure_methods(model, rs, m, methods, Ds, dbeta)), ("_all", figure_all(model, rs, m, methods, Ds, dbeta)), ("_dbeta", figure_dbeta(model, rs, m, methods, Ds)),
                                ("_octant", figure_octant(model, rs, methods, Ds, dbeta)))
                fig === nothing || println("saved $(save_figure(fig, joinpath(model_data_dir(CHECK, model), "time_evolution$name.png")))")
            end
        end
    end
    fig = figure_weights(scores)
    fig === nothing || println("saved $(save_figure(fig, joinpath(OUT_DIR, "time_evolution_weights.png")))")
    return nothing
end

main()
