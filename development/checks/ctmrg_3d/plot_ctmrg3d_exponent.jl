# Figures of check_ctmrg3d_exponent.jl, the scan of the exponent P of the :svd projectors U·S^P. Per model (in the folder of the model): the order parameter against β for every P, with BP and a reference, and its error.
# The best P is the P at which the order parameter equals the reference. In the last figure we show it against β/βc for all models, and test whether the best P of the classical Ising
# model (g = 0, exact reference) also works for the other models.

ENV["GKSwstype"] = "nul"

using Plots
using Printf
using LinearAlgebra
include(joinpath(@__DIR__, "..", "..", "tools", "save_figure.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "..", "reference", "references.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
const CHECK = "checks/check_ctmrg3d_exponent"
const OUT_DIR = joinpath(DATA_DIR, "checks", "check_ctmrg3d_exponent")
const REFERENCE_CASE = "vbpeps_bp"                 # the reference: this case of comparing_algorithms on the same PEPO (tfim_g0: the magnetization of Talapov and Blöte)
const MAX_EPS = 1.0e-5                             # a point with a larger ϵ is a cross, and is not used for the best P
const FIXED_P = 0.15                               # one P for all models and β, for comparison
# ======================================================================================================================

function read_csv(path)
    lines = readlines(path)
    names = Symbol.(split(lines[1], ','))
    return [Dict(zip(names, split(l, ','; limit = length(names)))) for l in lines[2:end] if !isempty(strip(l)) && l != lines[1]]
end
num(s) = (x = tryparse(Float64, s); x === nothing ? NaN : x)

order(m, r) = order_parameter(m, num(r[:obs1]), num(r[:obs2]))

# the newest row per β of the rows rs: β => row
function newest(rs)
    best = Dict{Float64, Any}()
    for r in rs
        β = num(r[:beta])
        (!haskey(best, β) || r[:run] >= best[β][:run]) && (best[β] = r)
    end
    return best
end

# linear interpolation of y(x) at x0 (x increasing); nothing outside the range
function interpolate(x, y, x0)
    k = findfirst(i -> x[i] <= x0 <= x[i+1], 1:length(x)-1)
    k === nothing && return nothing
    return y[k] + (x0 - x[k]) / (x[k+1] - x[k]) * (y[k+1] - y[k])
end

# the P with order parameter ref, for increasing (P, order parameter) points; nothing when ref lies outside the scan
function best_P(ps, os, ref)
    k = findfirst(i -> os[i] <= ref <= os[i+1] && os[i+1] > os[i], 1:length(ps)-1)
    k === nothing && return nothing
    return ps[k] + (ref - os[k]) / (os[k+1] - os[k]) * (ps[k+1] - ps[k])
end

# The scan of one model at the smallest dims: per β the converged points with P > 0, the reference and the best P; and the figure
function scan_model(model, D, pepo, rows)
    m = model_settings("$(model)_D$D")
    scan = filter(r -> r[:P] != "BP", rows)
    isempty(scan) && return nothing
    dims_of(r) = (parse(Int, r[:chi_env]), parse(Int, r[:chi_peps]))
    all_dims = sort(unique(dims_of.(scan)))
    dims = all_dims[1]
    bp = newest(filter(r -> r[:P] == "BP", rows))
    vb = Dict(r.beta => order_parameter(m, r.obs1, r.obs2) for r in newest_rows(r -> r.beta, filter(r -> r.case == REFERENCE_CASE && r.D_CE == D && r.pepo == pepo && !occursin("failed", r.check), read_results("comparing_algorithms", model))))
    ref(β) = m.exact ? talapov_blote_magnetization(β) : get(vb, β, NaN)
    title = "$model, $pepo, (χenv, χpeps, D_CE) = ($(dims[1]), $(dims[2]), $D)"
    p1 = plot(; title, xlabel = "β", ylabel = "order parameter", legend = :outerright, legendfontsize = 6)
    p2 = plot(; title = "Error", xlabel = "β", ylabel = "order parameter - reference", legend = false)
    ps = sort(unique(num(r[:P]) for r in scan))
    points = Dict{Float64, Vector{Tuple{Float64, Float64}}}()
    for (i, P) in enumerate(ps), d in all_dims
        c = sort(collect(newest(filter(r -> num(r[:P]) == P && dims_of(r) == d, scan))); by = first)
        isempty(c) && continue
        color = P == 0 ? :black : cgrad(:turbo)[0.05 + 0.9 * (i - 1) / max(length(ps) - 1, 1)]
        ok = filter(x -> num(x[2][:eps_last]) <= MAX_EPS, c)
        bad = filter(x -> !(num(x[2][:eps_last]) <= MAX_EPS), c)
        small = d == dims
        style = small ? (; marker = :circle, markersize = 3) : (; marker = :utriangle, markersize = 4, markercolor = :white, markerstrokecolor = color, linestyle = :dot)
        for (p, f) in ((p1, x -> order(m, x[2])), (p2, x -> order(m, x[2]) - ref(x[1])))
            isempty(ok) || plot!(p, first.(ok), f.(ok); color, style..., label = "P = $P" * (small ? "" : ", ($(d[1]), $(d[2]))"))
            isempty(bad) || scatter!(p, first.(bad), f.(bad); color, marker = :xcross, markersize = 4, label = isempty(ok) ? "P = $P (not converged)" : "")
        end
        small && P > 0 && foreach(x -> push!(get!(points, x[1], Tuple{Float64, Float64}[]), (P, order(m, x[2]))), ok)
    end
    b = sort(collect(bp); by = first)
    b = filter(x -> haskey(points, x[1]), b)
    plot!(p1, first.(b), [order(m, x[2]) for x in b]; color = :gray, linestyle = :dash, label = "BP")
    plot!(p2, first.(b), [order(m, x[2]) - ref(x[1]) for x in b]; color = :gray, linestyle = :dash, label = "")
    βs = sort(collect(keys(points)))
    plot!(p1, βs, ref.(βs); color = :black, linewidth = 2, label = m.exact ? "Exact" : "vbPEPS")
    hline!(p2, [0.0]; color = :black, label = "")
    foreach(p -> vline!(p, [m.beta_c]; color = :gray, linestyle = :dot, label = ""), (p1, p2))
    # limits from the converged points: a point that did not converge can lie far outside
    lims(v) = isempty(v) ? (0.0, 1.0) : (minimum(v) - 0.05 * (maximum(v) - minimum(v) + 1.0e-3), maximum(v) + 0.05 * (maximum(v) - minimum(v) + 1.0e-3))
    β_max = m.exact ? 0.25 : maximum(βs)     # the upper limit of the β axis
    foreach(p -> plot!(p; xlims = (minimum(βs) - 0.001, β_max + 0.001)), (p1, p2))
    plot!(p1; ylims = lims([o for β in βs if β <= β_max for (_, o) in points[β]]))
    plot!(p2; ylims = lims(filter(isfinite, [o - ref(β) for β in βs for (_, o) in points[β]])))
    fig = panel_figure([p1, p2]; layout = grid(1, 2, widths = [0.56, 0.44]), size = (1300, 480), left_margin = 8Plots.mm, bottom_margin = 6Plots.mm)
    println("saved $(save_figure(fig, joinpath(model_data_dir(CHECK, model), "exponent_D$(D)_$pepo.png")))")
    table = map(βs) do β
        pts = sort(points[β])
        (; β, t = β / m.beta_c, pts, ref = ref(β), bp = haskey(bp, β) ? order(m, bp[β]) : NaN, P = β > m.beta_c && isfinite(ref(β)) ? best_P(first.(pts), last.(pts), ref(β)) : nothing)
    end
    return (; model = "$model, D_CE $D", exact = m.exact, table)
end

function main()
    mkpath(OUT_DIR)
    scans = Any[]
    for model in models_with_results(CHECK)
        rows = read_csv(joinpath(model_data_dir(CHECK, model), "results.csv"))
        for (D, pepo) in sort(unique((r[:D_CE], r[:pepo]) for r in rows))
            scan = scan_model(model, parse(Int, D), pepo, filter(r -> r[:D_CE] == D && r[:pepo] == pepo, rows))
            scan === nothing || push!(scans, scan)
        end
    end
    # the best P of g = 0 as a function of β/βc
    k = findfirst(s -> s.exact, scans)
    g0 = k === nothing ? [] : [(x.t, x.P) for x in scans[k].table if x.P !== nothing]
    P_g0(t) = length(g0) < 2 ? nothing : interpolate(first.(g0), last.(g0), t)
    p1 = plot(; xlabel = "β/βc", ylabel = "best P", legend = :outerright, legendfontsize = 6, title = "Best P")
    p2 = plot(; xlabel = "β/βc", ylabel = "|error|, order parameter", yscale = :log10, legend = :outerright, legendfontsize = 6, title = "P of g = 0 (line) and P = 1/2 (dotted)")
    open(joinpath(OUT_DIR, "exponent_best_P.csv"), "w") do io
        println(io, "model,beta,beta_over_betac,reference,bp,best_P,error_P05,error_P$(FIXED_P),P_of_g0,error_P_of_g0")
        for (i, s) in enumerate(scans)
            errors = map(s.table) do x
                m_at(P) = P === nothing ? NaN : something(interpolate(first.(x.pts), last.(x.pts), P), NaN)
                P0 = P_g0(x.t)
                e = (; t = x.t, half = m_at(0.5) - x.ref, fixed = m_at(FIXED_P) - x.ref, g0 = m_at(P0) - x.ref)
                println(io, join((replace(s.model, ", " => " "), x.β, x.t, x.ref, x.bp, something(x.P, NaN), e.half, e.fixed, something(P0, NaN), e.g0), ","))
                e
            end
            c = [(x.t, x.P) for x in s.table if x.P !== nothing]
            isempty(c) || plot!(p1, first.(c), last.(c); color = i, marker = :circle, markersize = 4, label = s.model)
            for (key, linestyle, label) in ((:g0, :solid, s.model), (:half, :dot, ""))
                e = [(x.t, max(abs(x[key]), 1.0e-5)) for x in errors if isfinite(x[key]) && x.t > 1]
                isempty(e) || plot!(p2, first.(e), last.(e); color = i, linestyle, marker = :circle, markersize = 3, label)
            end
            e = filter(x -> isfinite(x.g0) && x.t > 1, errors)
            isempty(e) || @printf("%-22s rms error above βc: P = 1/2 %.3f, P = %.2f %.3f, P of g = 0 %.3f (%d β)\n", s.model, sqrt(sum(x.half^2 for x in e) / length(e)), FIXED_P,
                                  sqrt(sum(x.fixed^2 for x in e) / length(e)), sqrt(sum(x.g0^2 for x in e) / length(e)), length(e))
        end
    end
    fig = panel_figure([p1, p2]; layout = (1, 2), size = (1400, 500), left_margin = 8Plots.mm, bottom_margin = 6Plots.mm)
    println("saved $(save_figure(fig, joinpath(OUT_DIR, "exponent_best_P.png")))")
    return nothing
end

main()
