# Plots of check_pepo_fidelity.jl: per g the per-site infidelity |1 - F| against β (log scale), one line per case, from the newest run of that g.
# Color: D_CE; solid lines: the D_CE ladder at Δβ 0.005, dashed: other Δβ (marker shape per Δβ); dotted: doubling; dash-dot: truncated once.
# The gray line is βc.
# A second figure per g shows, for every D_CE with several Δβ, the difference of 1 - F with the same D_CE at its smallest Δβ.

ENV["GKSwstype"] = "nul"

using Plots
include(joinpath(@__DIR__, "..", "..", "profiling", "tools", "save_figure.jl"))   # save_figure: PDF by default, PNG with CE_PLOT_FORMAT

const RESULTS_FILE = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "checks", "pepo_fidelity", "results.csv"))
const OUT_DIR = dirname(RESULTS_FILE)
const BETA_C = Dict(0.0 => 0.2217, 4.5 => 0.3845)
const FLOOR = 1.0e-16                  # |1 - F| below this is drawn at FLOOR
const DBETA_BASE = "0.005"             # Δβ of the D_CE ladder (solid lines)

function read_rows(path)
    lines = readlines(path)
    names = Symbol.(split(lines[1], ','))
    return [Dict(zip(names, split(l, ','))) for l in lines[2:end] if !isempty(strip(l)) && l != lines[1]]
end

style(r) = r[:kind] == "doubling" ? :dot : r[:kind] == "truncated" ? :dashdot : r[:dbeta] == DBETA_BASE ? :solid : :dash
const DBETA_MARKERS = Dict("0.01" => :utriangle, "0.005" => :circle, "0.0025" => :rect, "0.00125" => :diamond)
marker(r) = r[:kind] == "evolve" ? get(DBETA_MARKERS, r[:dbeta], :star5) : :circle
num(rs, k) = parse.(Float64, getindex.(rs, k))

# The Bethe estimate of F is not bounded by 1: a negative 1 - F is drawn as |1 - F| with an open marker. The dashed gray line is the largest
# |1 - F| among the negative values of this run: curves of different D_CE below it are not resolved by BP.
function plot_infidelity(g, rg, newest)
    p = plot(; title = "g = $g, reference $(rg[1][:reference]) (run $newest)", xlabel = "β", ylabel = "|1 - F| per site", yscale = :log10,
             legend = :outerright, size = (950, 520), titlefontsize = 10, legendfontsize = 7)
    Ds = sort(unique(parse.(Int, getindex.(rg, :D))))
    for c in unique(getindex.(rg, :case))
        rc = sort(filter(r -> r[:case] == c, rg); by = r -> parse(Float64, r[:beta]))
        x, v = num(rc, :beta), num(rc, :infidelity)
        y = max.(abs.(v), FLOOR)
        col = findfirst(==(parse(Int, rc[1][:D])), Ds)
        plot!(p, x, y; color = col, linestyle = style(rc[1]), marker = marker(rc[1]), markersize = 3, markerstrokecolor = col, label = c)
        n = v .< 0
        any(n) && scatter!(p, x[n], y[n]; markershape = marker(rc[1]), markercolor = :white, markerstrokecolor = col, markersize = 4, label = "")
        nc = [r[:converged] != "true" for r in rc]
        any(nc) && scatter!(p, x[nc], y[nc]; markershape = :xcross, color = :black, markersize = 5, label = "")
    end
    neg = filter(<(0), num(rg, :infidelity))
    if !isempty(neg)
        scatter!(p, [NaN], [NaN]; markershape = :circle, markercolor = :white, markerstrokecolor = :black, label = "1 - F < 0")
        hline!(p, [maximum(abs, neg)]; color = :gray, linestyle = :dash, label = "largest negative 1 - F")
    end
    haskey(BETA_C, g) && vline!(p, [BETA_C[g]]; color = :gray, linestyle = :dot, label = "βc")
    return p
end

# For every evolved D_CE with several Δβ: (1 - F)(Δβ) - (1 - F)(smallest Δβ) against β, one panel per D_CE (linear axis)
function plot_dbeta_differences(g, rg, newest)
    ev = filter(r -> r[:kind] == "evolve", rg)
    Ds = sort(unique(parse.(Int, getindex.(ev, :D))))
    Ds = filter(D -> length(unique(r[:dbeta] for r in ev if parse(Int, r[:D]) == D)) > 1, Ds)
    isempty(Ds) && return nothing
    panels = map(Ds) do D
        rD = filter(r -> parse(Int, r[:D]) == D, ev)
        db0 = argmin(s -> parse(Float64, s), unique(getindex.(rD, :dbeta)))     # the smallest Δβ of this D_CE
        base = Dict(r[:beta] => parse(Float64, r[:infidelity]) for r in rD if r[:dbeta] == db0)
        p = plot(; title = "D_CE $D: (1 - F)(Δβ) - (1 - F)(Δβ $db0)", xlabel = "β", ylabel = "difference", titlefontsize = 9,
                 legendfontsize = 7, legend = :topleft)
        for db in sort(unique(getindex.(rD, :dbeta)); by = s -> parse(Float64, s), rev = true)
            db == db0 && continue
            rc = sort(filter(r -> r[:dbeta] == db && haskey(base, r[:beta]), rD); by = r -> parse(Float64, r[:beta]))
            plot!(p, num(rc, :beta), [parse(Float64, r[:infidelity]) - base[r[:beta]] for r in rc]; marker = get(DBETA_MARKERS, db, :star5),
                  markersize = 3, label = "Δβ $db")
        end
        hline!(p, [0.0]; color = :black, linewidth = 0.5, label = "")
        haskey(BETA_C, g) && vline!(p, [BETA_C[g]]; color = :gray, linestyle = :dot, label = "")
        p
    end
    return plot(panels...; layout = (length(panels), 1), size = (800, 330 * length(panels)),
                plot_title = "g = $g, reference $(rg[1][:reference]) (run $newest)", plot_titlefontsize = 10, left_margin = 5Plots.mm)
end

function main()
    rows = read_rows(RESULTS_FILE)
    for g in sort(unique(num(rows, :g)))
        rg = filter(r -> parse(Float64, r[:g]) == g, rows)
        newest = maximum(getindex.(rg, :run))
        rg = filter(r -> r[:run] == newest, rg)
        path = joinpath(OUT_DIR, "pepo_fidelity_g$(g).png")
        path = save_figure(plot_infidelity(g, rg, newest), path)
        println("saved $path")
        pd = plot_dbeta_differences(g, rg, newest)
        pd === nothing && continue
        path = joinpath(OUT_DIR, "pepo_fidelity_dbeta_g$(g).png")
        path = save_figure(pd, path)
        println("saved $path")
    end
end

main()
