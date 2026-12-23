# Plots of the P scan of the :svd projectors U·S^P (part pscan of submit_new_methods.sh). Per model: the order parameter against β for every P, with BP and a reference, and its error.
# The best P is the P at which the order parameter equals the reference. In the last figure we show it against β/βc for all models, and test whether the best P of the classical Ising
# model (g = 0, exact reference) also works for the other models.

ENV["GKSwstype"] = "nul"

using Plots
using Printf
include(joinpath(@__DIR__, "..", "tools", "save_figure.jl"))   # save_figure: screen and thesis versions (PDF)
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "model_pepos.jl"))   # beta_c of the models

# ======================================================================================================================
# Settings
# ======================================================================================================================
const RESULTS_FILE = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "profiling", "comparing", "models_3D_CE_results.csv"))
const OUT_DIR = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "profiling", "comparing", "models_pscan_plots"))
const RUN_PREFIX = "0_pscan"                       # the runs of the P scan
const CASE_P = Dict("svd_P0long" => 0.0, "svd_P010" => 0.10, "svd_P015" => 0.15, "svd_P020" => 0.20, "svd_P030" => 0.30, "svd_P05" => 0.50)
const REFERENCE_CASE = "vbpeps_bp"                 # the reference: vbPEPS on the same PEPO (ising_g0: the magnetization of Talapov and Blöte)
const MAX_EPS = 1.0e-5                             # a point with a larger ϵ is a cross, and is not used for the best P
const FIXED_P = 0.15                               # one P for all models and β, for comparison
# ======================================================================================================================

function read_csv(path)
    lines = readlines(path)
    names = Symbol.(split(lines[1], ','))
    return [Dict(zip(names, split(l, ','; limit = length(names)))) for l in lines[2:end] if !isempty(strip(l)) && l != lines[1]]
end
num(s) = (x = tryparse(Float64, s); x === nothing ? NaN : x)

# magnetization of the classical 3D Ising model (Talapov and Blöte 1996)
function ising_magnetization(β)
    β <= 0.2216544 && return 0.0
    t = 1 - 0.2216544 / β
    return t^0.32694109 * (1.6919045 - 0.34357731 * t^0.50842026 - 0.42572366 * t)
end

# the order parameter from the two observables of a row
function order(m, r)
    a, b = num(r[:obs1]), num(r[:obs2])
    return m.kind === :ising ? abs(a) : m.kind in (:bose_hubbard, :xy_field) ? abs(b) : hypot(a, b)
end

# the newest row per β of the rows rs: β => row
function newest(rs)
    best = Dict{Float64, Any}()
    for r in rs
        β = num(r[:beta])
        (!haskey(best, β) || r[:run] >= best[β][:run]) && (best[β] = r)
    end
    return best
end

row_settings(model) = model_settings(replace(replace(model, Regex("_($(join(PEPO_METHODS, "|")))(_w[0-9.]+)?\$") => ""), r"_D\d+$" => ""))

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
function scan_model(model, rows)
    m = row_settings(model)
    scan = filter(r -> startswith(r[:run], RUN_PREFIX) && haskey(CASE_P, r[:case]), rows)
    isempty(scan) && return nothing
    dims = minimum((parse(Int, r[:chi_env]), parse(Int, r[:chi_peps])) for r in scan)
    D = scan[1][:D_CE]
    at(rs, d) = filter(r -> (parse(Int, r[:chi_env]), parse(Int, r[:chi_peps])) == d, rs)
    bp = newest(filter(r -> r[:algorithm] == "BP" && r[:D_CE] == D, rows))
    vb = newest(filter(r -> r[:case] == REFERENCE_CASE && r[:D_CE] == D && !occursin("failed", r[:check]), rows))
    ref(β) = get(m, :exact, false) ? ising_magnetization(β) : haskey(vb, β) ? order(m, vb[β]) : NaN
    title = "$model, (χenv, χpeps, D_CE) = ($(dims[1]), $(dims[2]), $D)"
    p1 = plot(; title, xlabel = "β", ylabel = "order parameter", legend = :outerright, legendfontsize = 6)
    p2 = plot(; title = "Error", xlabel = "β", ylabel = "order parameter - reference", legend = false)
    ps = sort(collect(CASE_P); by = last)
    points = Dict{Float64, Vector{Tuple{Float64, Float64}}}()
    for (i, (case, P)) in enumerate(ps), d in sort(unique((parse(Int, r[:chi_env]), parse(Int, r[:chi_peps])) for r in scan))
        c = sort(collect(newest(filter(r -> r[:case] == case, at(scan, d)))); by = first)
        isempty(c) && continue
        color = P == 0 ? :black : cgrad(:turbo)[0.05 + 0.9 * (i - 2) / (length(ps) - 2)]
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
    plot!(p1, βs, ref.(βs); color = :black, linewidth = 2, label = get(m, :exact, false) ? "Exact" : "vbPEPS")
    hline!(p2, [0.0]; color = :black, label = "")
    foreach(p -> vline!(p, [m.beta_c]; color = :gray, linestyle = :dot, label = ""), (p1, p2))
    fig = panel_figure([p1, p2]; layout = grid(1, 2, widths = [0.56, 0.44]), size = (1300, 480), left_margin = 8Plots.mm, bottom_margin = 6Plots.mm)
    println("saved $(save_figure(fig, joinpath(OUT_DIR, "pscan_$model.png")))")
    table = map(βs) do β
        pts = sort(points[β])
        (; β, t = β / m.beta_c, pts, ref = ref(β), bp = haskey(bp, β) ? order(m, bp[β]) : NaN, P = β > m.beta_c && isfinite(ref(β)) ? best_P(first.(pts), last.(pts), ref(β)) : nothing)
    end
    return (; model, table)
end

function main()
    mkpath(OUT_DIR)
    all_rows = read_csv(RESULTS_FILE)
    models = sort(unique(r[:model] for r in all_rows if startswith(r[:run], RUN_PREFIX)))
    scans = filter(!isnothing, [scan_model(model, filter(r -> r[:model] == model, all_rows)) for model in models])
    # the best P of g = 0 as a function of β/βc
    k = findfirst(s -> s.model == "ising_g0", scans)
    g0 = k === nothing ? [] : [(x.t, x.P) for x in scans[k].table if x.P !== nothing]
    P_g0(t) = length(g0) < 2 ? nothing : interpolate(first.(g0), last.(g0), t)
    p1 = plot(; xlabel = "β/βc", ylabel = "best P", legend = :outerright, legendfontsize = 6, title = "Best P")
    p2 = plot(; xlabel = "β/βc", ylabel = "|error|, order parameter", yscale = :log10, legend = :outerright, legendfontsize = 6, title = "P of g = 0 (line) and P = 1/2 (dotted)")
    open(joinpath(OUT_DIR, "best_P.csv"), "w") do io
        println(io, "model,beta,beta_over_betac,reference,bp,best_P,error_P05,error_P$(FIXED_P),P_of_g0,error_P_of_g0")
        for (i, s) in enumerate(scans)
            errors = map(s.table) do x
                m_at(P) = P === nothing ? NaN : something(interpolate(first.(x.pts), last.(x.pts), P), NaN)
                P0 = P_g0(x.t)
                e = (; t = x.t, half = m_at(0.5) - x.ref, fixed = m_at(FIXED_P) - x.ref, g0 = m_at(P0) - x.ref)
                println(io, join((s.model, x.β, x.t, x.ref, x.bp, something(x.P, NaN), e.half, e.fixed, something(P0, NaN), e.g0), ","))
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
    println("saved $(save_figure(fig, joinpath(OUT_DIR, "best_P.png")))")
    return nothing
end

main()
