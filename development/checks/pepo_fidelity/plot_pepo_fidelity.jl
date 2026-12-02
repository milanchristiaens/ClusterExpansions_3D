# Plots of check_pepo_fidelity.jl: per g the per-site infidelity 1 - F against β (log scale), one line per case, from the newest run of that g.
# Solid lines: the D_CE ladder at Δβ 0.005; dashed: other Δβ; dotted: doubling; dash-dot: truncated once. The gray line is βc.

ENV["GKSwstype"] = "nul"

using Plots

const RESULTS_FILE = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "checks", "pepo_fidelity", "results.csv"))
const OUT_DIR = dirname(RESULTS_FILE)
const BETA_C = Dict(0.0 => 0.2217, 4.5 => 0.3845)
const FLOOR = 1.0e-16                  # 1 - F below this (or negative, BP noise) is drawn at FLOOR

function read_rows(path)
    lines = readlines(path)
    names = Symbol.(split(lines[1], ','))
    return [Dict(zip(names, split(l, ','))) for l in lines[2:end] if !isempty(strip(l)) && l != lines[1]]
end

style(r) = r[:kind] == "doubling" ? :dot : r[:kind] == "truncated" ? :dashdot : r[:dbeta] == "0.005" ? :solid : :dash

function main()
    rows = read_rows(RESULTS_FILE)
    for g in sort(unique(parse.(Float64, getindex.(rows, :g))))
        rg = filter(r -> parse(Float64, r[:g]) == g, rows)
        newest = maximum(getindex.(rg, :run))
        rg = filter(r -> r[:run] == newest, rg)
        p = plot(; title = "g = $g, reference $(rg[1][:reference]) (run $newest)", xlabel = "β", ylabel = "1 - F per site", yscale = :log10,
                 legend = :outerright, size = (900, 500), titlefontsize = 10, legendfontsize = 7)
        haskey(BETA_C, g) && vline!(p, [BETA_C[g]]; color = :gray, linestyle = :dot, label = "βc")
        for c in unique(getindex.(rg, :case))
            rc = sort(filter(r -> r[:case] == c, rg); by = r -> parse(Float64, r[:beta]))
            x = parse.(Float64, getindex.(rc, :beta))
            y = max.(parse.(Float64, getindex.(rc, :infidelity)), FLOOR)
            plot!(p, x, y; linestyle = style(rc[1]), marker = :circle, markersize = 3, label = c)
            nc = [r[:converged] != "true" for r in rc]
            any(nc) && scatter!(p, x[nc], y[nc]; markershape = :xcross, color = :black, markersize = 5, label = "")
        end
        path = joinpath(OUT_DIR, "pepo_fidelity_g$(g).png")
        savefig(p, path)
        println("saved $path")
    end
end

main()
