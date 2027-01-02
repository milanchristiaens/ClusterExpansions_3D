# The figures of check_cluster_expansion.jl: the error of ⟨σˣ⟩ per site that only comes from the cluster expansion, for every P.
# First against Δβ on the infinite lattice, also for P = 3 extrapolated to Δβ = 0; then against the time of the evolution in 2D; and last the small pieces next to the infinite lattice.
# A table of the PEPOs of the package goes to the terminal.

ENV["GKSwstype"] = "nul"

using Plots
using Plots: mm
using Printf
include(joinpath(@__DIR__, "..", "..", "tools", "figures", "save_figure.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "figures", "log_axis.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "runs", "run_tools.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
const DIR = joinpath(DATA_DIR, "checks", "cluster_expansion")
const COLORS = Dict(2 => :gray50, 3 => :royalblue, 4 => :darkorange, 5 => :seagreen, 6 => :purple, 7 => :deeppink)
const RUN_DBETAS = (0.0025, 0.02)                      # the time steps of our runs
const GOAL = 1.0e-3                                    # the error that we want for an observable
const FLOOR = 1.0e-10                                  # smaller errors are rounding errors
const TIME_LOOP = 5                                    # the bond dimension of the square of four sites in the figure of the time
const SMALL_PS = [2, 3, 4]                             # the values of P in the figure of the small pieces
default(; markerstrokewidth = 0, gridalpha = 0.25, markersize = 4)
# ======================================================================================================================

number(x) = something(tryparse(Float64, x), NaN)
function read_rows()
    rows = NamedTuple[]
    for name in ("results.csv", "results_laptop.csv")
        path = joinpath(DIR, name)
        isfile(path) || continue
        lines = readlines(path)
        names = Tuple(Symbol.(split(lines[1], ',')))
        append!(rows, [NamedTuple{names}(Tuple(n in (:run, :part, :lattice) ? String(x) : number(x) for (n, x) in zip(names, split(l, ',')))) for l in lines[2:end]])
    end
    # the newest run of every point
    newest = Dict{Any, NamedTuple}()
    for r in rows
        k = (r.part, r.lattice, r.g, r.beta, r.P, r.loop_dim, r.steps)
        (!haskey(newest, k) || newest[k].run < r.run) && (newest[k] = r)
    end
    return collect(values(newest))
end

# the errors of one P against Δβ, the smallest Δβ first
function curve(rows, lattice, β, P)
    rs = sort([r for r in rows if r.lattice == lattice && r.beta == β && r.P == P]; by = r -> r.dbeta)
    return (; dbeta = [r.dbeta for r in rs], steps = [r.steps for r in rs], err = [r.sx_error for r in rs])
end
# The error that is left after an extrapolation to Δβ = 0 from Δβ and 2Δβ (the error goes as Δβ²), or also 4Δβ (with a term Δβ³). One point per smallest Δβ
function extrapolated(c, n)
    at = 1:(length(c.dbeta) - n + 1)
    two(i) = (4c.err[i] - c.err[i + 1]) / 3
    err = [n == 2 ? two(i) : (8two(i) - two(i + 1)) / 7 for i in at]
    return (; dbeta = c.dbeta[at], steps = [sum(c.steps[i:(i + n - 1)]) for i in at], err)
end
const EXTRAPOLATIONS = ((2, :dash, :diamond, "P = 3, extrapolated (2 Δβ)"), (3, :dot, :star5, "P = 3, extrapolated (3 Δβ)"))

function draw!(p, x, err; kwargs...)
    keep = [i for i in eachindex(err) if isfinite(x[i]) && abs(err[i]) > FLOOR]
    isempty(keep) || plot!(p, x[keep], abs.(err[keep]); marker = :circle, kwargs...)
    return p
end
function error_axes(xs, errs; xlabel, title, legend)
    xlims, xticks = log_axis(xs)
    ylims, yticks = log_axis(filter(>(FLOOR), abs.(errs)))
    return plot(; xscale = :log10, yscale = :log10, xlims, xticks, ylims, yticks, xlabel, ylabel = "|error of ⟨σˣ⟩|", title, legend)
end

# ----------------------------------------------------------------------------------------------------------------------
function dbeta_figure(rows, lattice)
    rs = [r for r in rows if r.part == "infinite" && r.lattice == lattice]
    isempty(rs) && return nothing
    Ps = Int.(sort(unique(r.P for r in rs)))
    panels = map(enumerate(sort(unique(r.beta for r in rs)))) do (i, β)
        here = [r for r in rs if r.beta == β]
        p = error_axes([r.dbeta for r in here], [[r.sx_error for r in here]; GOAL]; xlabel = "Δβ", title = "$lattice lattice, g = $(here[1].g), β = $β", legend = i == 1 ? :bottomright : false)
        vspan!(p, collect(RUN_DBETAS); color = :gray, alpha = 0.15, label = "Δβ of our runs")
        hline!(p, [GOAL]; color = :black, linestyle = :dot, label = "")
        for P in Ps
            c = curve(rs, lattice, β, P)
            draw!(p, c.dbeta, c.err; color = COLORS[P], label = "P = $P")
        end
        c = curve(rs, lattice, β, 3)
        for (n, linestyle, marker, label) in EXTRAPOLATIONS
            length(c.dbeta) >= n || continue
            e = extrapolated(c, n)
            draw!(p, e.dbeta, e.err; color = COLORS[3], linestyle, marker, label)
        end
        p
    end
    return save_figure(panel_figure(panels; layout = (1, length(panels)), size = (700 * length(panels), 560), left_margin = 8mm, bottom_margin = 8mm, top_margin = 3mm), joinpath(DIR, "error_dbeta_$lattice"))
end

# The time of an evolution in 2D: one PEPO for every Δβ and its steps. An extrapolation needs two or three evolutions
function time_figure(rows)
    times = Dict{Int, Tuple{Float64, Float64}}()
    for P in 2:5
        rs = [r for r in rows if r.part == "package" && r.P == P && r.loop_dim == TIME_LOOP]
        isempty(rs) || (times[P] = (minimum(r.build_s for r in rs), minimum(r.step_s for r in rs)))
    end
    rs = [r for r in rows if r.part == "infinite" && r.lattice == "2D" && haskey(times, Int(r.P))]
    (isempty(rs) || !haskey(times, 3)) && return nothing
    seconds(P, steps, n = 1) = n * times[P][1] .+ steps .* times[P][2]
    panels = map(enumerate(sort(unique(r.beta for r in rs)))) do (i, β)
        here = [r for r in rs if r.beta == β]
        p = error_axes(vcat([seconds(P, curve(here, "2D", β, P).steps) for P in keys(times)]...), [[r.sx_error for r in here]; GOAL]; xlabel = "time of the evolution [s]",
                       title = "2D lattice, g = $(here[1].g), β = $β", legend = i == 1 ? :topright : false)
        hline!(p, [GOAL]; color = :black, linestyle = :dot, label = "")
        for P in sort(collect(keys(times)))
            c = curve(here, "2D", β, P)
            draw!(p, seconds(P, c.steps), c.err; color = COLORS[P], label = "P = $P")
        end
        for (n, linestyle, marker, label) in EXTRAPOLATIONS
            e = extrapolated(curve(here, "2D", β, 3), n)
            draw!(p, seconds(3, e.steps, n), e.err; color = COLORS[3], linestyle, marker, label)
        end
        p
    end
    return save_figure(panel_figure(panels; layout = (1, length(panels)), size = (700 * length(panels), 560), left_margin = 8mm, bottom_margin = 8mm, top_margin = 3mm), joinpath(DIR, "error_time_2D"))
end

function pieces_figure(rows)
    panels = map((("2D", "3x3x1", "3 x 3 sites"), ("3D", "2x2x2", "2 x 2 x 2 sites"))) do (lattice, piece, name)
        βs = intersect([r.beta for r in rows if r.lattice == lattice], [r.beta for r in rows if r.lattice == piece])
        isempty(βs) && return nothing
        β = minimum(βs)
        here = [r for r in rows if r.lattice in (lattice, piece) && r.beta == β && r.P in SMALL_PS]
        p = error_axes([r.dbeta for r in here], [r.sx_error for r in here]; xlabel = "Δβ", title = "$lattice, β = $β: infinite (filled) and $name (open)", legend = :bottomright)
        for P in SMALL_PS
            c, s = curve(here, lattice, β, P), curve(here, piece, β, P)
            draw!(p, c.dbeta, c.err; color = COLORS[P], label = "P = $P")
            draw!(p, s.dbeta, s.err; color = COLORS[P], linestyle = :dash, markercolor = :white, markerstrokewidth = 1, markerstrokecolor = COLORS[P], label = "")
        end
        p
    end
    all(isnothing, panels) && return nothing
    return save_figure(panel_figure(collect(panels); layout = (1, count(!isnothing, panels)), size = (700 * count(!isnothing, panels), 560), left_margin = 8mm, bottom_margin = 8mm, top_margin = 3mm),
                       joinpath(DIR, "error_small_pieces"))
end

function package_table(rows)
    rs = sort([r for r in rows if r.part == "package"]; by = r -> (r.dbeta, r.P, r.loop_dim))
    isempty(rs) && return nothing
    println("\nthe PEPO of one time step of the package in 2D; best: the same with every cluster up to P sites exact")
    println("   Δβ     P  loop   D   made in [s]  one step [s]  error of the square  error of f on 2 x 3 sites        best")
    for r in rs
        best = [b.f_error for b in rows if b.part == "patch" && b.lattice == "2x3x1" && b.P == r.P && b.steps == 1 && b.beta == r.beta]
        @printf("  %.3f  %2d  %3d  %3d  %11.1f  %12.3f  %19s  %25.1e  %10s\n", r.dbeta, r.P, r.loop_dim, r.D_layer, r.build_s, r.step_s, isnan(r.loop_error) ? "-" : @sprintf("%.1e", r.loop_error), r.f_error,
                isempty(best) ? "-" : @sprintf("%.1e", best[1]))
    end
end

rows = read_rows()
isempty(rows) && error("no results in $DIR")
for path in (dbeta_figure(rows, "2D"), dbeta_figure(rows, "3D"), time_figure(rows), pieces_figure(rows))
    path === nothing || println("saved ", path)
end
package_table(rows)
