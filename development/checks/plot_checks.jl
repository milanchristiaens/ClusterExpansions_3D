# The figures of the checks of CTMRG3D (data/checks/ctmrg) and of the vbPEPS (data/checks/vbpeps), written next to the results.csv of each check and model.
# The check of the imaginary time evolution has its own plot script (plot_imaginary_time_evolution.jl). The checks themselves run on Hortense or the laptop; copy their data to the laptop first.

using ClusterExpansions, Plots, Printf
using Plots.PlotMeasures
include(joinpath(@__DIR__, "..", "tools", "save_figure.jl"))
include(joinpath(@__DIR__, "..", "tools", "log_axis.jl"))
include(joinpath(@__DIR__, "..", "tools", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "reference", "references.jl"))
include(joinpath(@__DIR__, "..", "tools", "pepo_cost.jl"))
include(joinpath(@__DIR__, "..", "tools", "beta_figures.jl"))

# Only these checks (names separated by +), for example check_ctmrg_exponent; empty: all
const CHECKS = split(get(ENV, "CE_CHECKS", ""), '+'; keepempty = false)
# the projectors of the init and west_updates checks: each gets its own figure, <name>_svd.pdf, and <name>_obliqueclass.pdf for :oblique with class projectors
const CHECK_PROJECTORS = ["svd", "obliqueclass", "oblique"]
const EXPONENT_REFERENCE_CASE = "vbpeps_bp"   # the reference of the exponent check for a model without QMC: this case of comparing_algorithms on the same PEPO
const EXPONENT_MAX_EPS = 1.0e-5   # a point with a larger ϵ is a cross, and is not used for the best P
const EXPONENT_FIT_P = 0.01:0.001:1.0    # the values of P that we try for the single best P (linear interpolation between the P of the scan)
const EXPONENT_BETA_MAX = Dict("tfim_g0" => 0.25, "tfim_g4.5" => 0.45)   # the upper limit of the β axis (otherwise the largest β)
# A small CSV reader (no CSV.jl in the environment): a vector of rows (Dict column => string); the fields have no commas
function read_rows(path)
    lines = filter(!isempty, readlines(path))
    header = split(lines[1], ",")
    return [Dict(zip(header, split(l, ","; limit = length(header)))) for l in lines[2:end] if l != lines[1]]
end
num(r, k) = parse(Float64, r[k])
# The folder of a check and a model; the kind of the check is the second word of its name
check_task(check) = "checks/$(split(check, '_')[2])/$check"
check_dir(check, model) = model_data_dir(check_task(check), model)
check_rows(check, model) = (path = joinpath(check_dir(check, model), "results.csv"); isfile(path) ? read_rows(path) : Dict{SubString{String}, SubString{String}}[])

# The panels in rows × cols with one legend below them. entries: (label, attributes of its line), or with (; marker = true, color) a dot
function legend_figure(panels, entries, rows, cols; title, size)
    # we draw the legend ourselves, in pixels: a line of 28, a space and the text
    widths = [45 + 6.9 * length(label) + 24 for (label, _) in entries]
    legend = plot(; framestyle = :none, legend = false, ticks = false, xlims = (0, size[1]), ylims = (0, 1))
    x = (size[1] - sum(widths)) / 2
    for ((label, kw), width) in zip(entries, widths)
        haskey(kw, :marker) ? scatter!(legend, [x + 20], [0.5]; color = kw.color, markersize = 4, markerstrokewidth = 0) : plot!(legend, [x, x + 28], [0.5, 0.5]; kw...)
        annotate!(legend, x + 35, 0.5, text(label, 9, :left))
        x += width
    end
    low = 45 / (size[2] - 45)
    layout = grid(2, 1; heights = [1 - low, low])
    layout[1, 1] = grid(rows, cols)
    fig = plot([plot!(deepcopy(p); legend = false) for p in panels]..., legend; layout, size, plot_title = title, plot_titlefontsize = 13, left_margin = 7mm, bottom_margin = 6mm, top_margin = 3mm)
    THESIS_PANELS[fig] = panels
    return fig
end

setname(r) = "($(r["chi_env"]),$(r["chi_peps"]),$(r["D_CE"]))"

# check_ctmrg_init: one figure per kind of projectors with all sets and β together. The number of iterations depends on the set and on β, so we divide it by that of the reference start (BP) at the same set and β.
# Left: this ratio for every run, with its geometric mean per start; right: the difference of |m| with that of the reference start, which shows whether the start changes the result.
# A run that ends at another |m| than the reference (difference above INIT_SAME) gets a plus and a run that did not converge a cross; both are left out of the mean.
const INIT_STARTS = [("bp", "BP"), ("warm", "warm"), ("ones", "ones"), ("random", "random"), ("nishino_okunishi", "N-O")]   # N-O = Nishino-Okunishi
const INIT_FLOOR = 1.0e-8                         # smaller differences of |m| are drawn here
const INIT_SAME = 1.0e-3
const INIT_PROJECTORS = [CHECK_PROJECTORS; "octantleadweighted"; "octantgeneral"]
const INIT_TITLES = Dict("svd" => "SVD", "obliqueclass" => "oblique class", "octantleadweighted" => "octant lead", "octantgeneral" => "general octant")

function init_figure(rows, proj)
    rows = [r for r in rows if r["projectors"] == proj && isfinite(num(r, "m"))]
    starts = [s for s in INIT_STARTS if any(r -> r["init"] == s[1], rows)]
    reference = starts[1]
    key(r) = (setname(r), num(r, "beta"))
    ref = Dict(key(r) => r for r in rows if r["init"] == reference[1])
    rows = filter(r -> haskey(ref, key(r)), rows)
    sets, βs = unique(setname.(rows)), sort(unique(num.(rows, "beta")))
    ratio(r) = num(r, "iterations") / num(ref[key(r)], "iterations")
    Δm(r) = max(abs(abs(num(r, "m")) - abs(num(ref[key(r)], "m"))), INIT_FLOOR)
    good(r) = r["status"] == "converged" && Δm(r) < INIT_SAME
    xticks, xlims = (eachindex(starts), last.(starts)), (0.5, length(starts) + 0.5)
    name = get(INIT_TITLES, proj, proj)
    lo, hi = extrema(ratio.(rows)) .* (0.8, 1.25)
    powers = filter(k -> lo <= 2.0^k <= hi, -6:10)
    p1 = plot(; title = "$name, iterations", titlefontsize = 11, ylabel = "iterations / those of the $(reference[2]) start", yscale = :log2, xticks, xlims, ylims = (lo, hi), legend = false,
              yticks = (2.0 .^ powers, [k < 0 ? "1/$(2^-k)" : "$(2^k)" for k in powers]))
    p2 = plot(; title = "$name, order parameter", titlefontsize = 11, ylabel = "| |m| - |m| of the $(reference[2]) start |", yscale = :log10, xticks, xlims, legend = :outerright, legendfontsize = 7,
              yticks = 10.0 .^ (-8:2:0), ylims = (INIT_FLOOR / 2, 2))
    hline!(p1, [1.0]; color = :gray, linestyle = :dot)
    for (k, (init, _)) in enumerate(starts)
        here = [r for r in rows if r["init"] == init]
        for (a, s) in enumerate(sets), (b, β) in enumerate(βs)
            rr = [r for r in here if key(r) == (s, β)]
            # the β next to each other inside the column of a start
            x = k - 0.3 + 0.6 * (b - 0.5) / length(βs)
            color = cgrad(:viridis)[length(βs) == 1 ? 0.5 : 0.95 * (b - 1) / (length(βs) - 1)]
            shape(r) = r["status"] != "converged" ? :xcross : good(r) ? [:circle, :diamond, :rect, :utriangle][mod1(a, 4)] : :cross
            for markershape in unique(shape.(rr))
                c = [r for r in rr if shape(r) == markershape]
                isempty(c) || foreach(((p, f),) -> scatter!(p, fill(x, length(c)), f.(c); color, markershape, markersize = 4, markerstrokewidth = 0.5, label = ""), ((p1, ratio), (p2, Δm)))
            end
        end
        same = filter(good, here)
        isempty(same) || plot!(p1, [k - 0.35, k + 0.35], fill(exp(sum(log.(ratio.(same))) / length(same)), 2); color = :red3, linewidth = 2)
    end
    # the legend: a colour per β, a marker per set, the mean and the cross
    for (b, β) in enumerate(βs)
        scatter!(p2, [NaN], [NaN]; color = cgrad(:viridis)[length(βs) == 1 ? 0.5 : 0.95 * (b - 1) / (length(βs) - 1)], markershape = :circle, markersize = 4, label = "β = $β")
    end
    foreach(((a, s),) -> scatter!(p2, [NaN], [NaN]; color = :white, markershape = [:circle, :diamond, :rect, :utriangle][mod1(a, 4)], markersize = 4, label = s), enumerate(sets))
    scatter!(p2, [NaN], [NaN]; color = :black, markershape = :cross, markersize = 4, label = "another |m|")
    scatter!(p2, [NaN], [NaN]; color = :black, markershape = :xcross, markersize = 4, label = "not converged")
    plot!(p2, [NaN], [NaN]; color = :red3, linewidth = 2, label = "geometric mean (left)")
    return panel_figure([p1, p2]; layout = grid(1, 2, widths = [0.45, 0.55]), size = (1300, 480), left_margin = 8mm, bottom_margin = 6mm, top_margin = 5mm)
end

function plot_init(rows, dir)
    for proj in INIT_PROJECTORS
        any(r -> r["projectors"] == proj, rows) || continue
        @info "wrote $(save_figure(init_figure(rows, proj), joinpath(dir, "init_$proj.png")))"
    end
    init_table(rows)
end

# The table of check_ctmrg_init: per (set, β, projectors) the iterations of the BP start, the warm start and :ones, and the mean (min-max) of the seeds of the other starts
function init_table(rows)
    stat(v) = isempty(v) ? "-" : length(v) == 1 ? @sprintf("%.0f", v[1]) : @sprintf("%.1f (%.0f-%.0f)", sum(v) / length(v), minimum(v), maximum(v))
    println("\n===== check_ctmrg_init: CTMRG3D iterations per start; * = not all converged, + = another |m| than BP =====")
    println(rpad("set", 12), rpad("β", 7), rpad("projectors", 20), rpad("|m| of BP", 12), rpad("BP", 18), rpad("warm", 18), rpad("ones", 18), rpad("random: mean (min-max)", 34), "Nishino-Okunishi: mean (min-max)")
    for s in unique(setname.(rows)), β in sort(unique(num.(rows, "beta"))), proj in INIT_PROJECTORS
        sel = [r for r in rows if setname(r) == s && num(r, "beta") == β && r["projectors"] == proj]
        isempty(sel) && continue
        m_bp = [abs(num(r, "m")) for r in sel if r["init"] == "bp"]
        other(rr) = !isempty(m_bp) && any(r -> !(abs(abs(num(r, "m")) - m_bp[1]) < INIT_SAME), rr)
        col(init) = (rr = [r for r in sel if r["init"] == init];
                     isempty(rr) ? "-" : stat(num.(rr, "iterations")) * (all(r -> r["status"] == "converged", rr) ? "" : " *") * (other(rr) ? " +" : ""))
        println(rpad(s, 12), rpad(β, 7), rpad(proj, 20), rpad(isempty(m_bp) ? "-" : @sprintf("%.5f", m_bp[1]), 12), rpad(col("bp"), 18), rpad(col("warm"), 18), rpad(col("ones"), 18), rpad(col("random"), 34), col("nishino_okunishi"))
    end
end

# check_ctmrg_eigensolvers (the solvers of ρ_F in CTMRG3DOctant). Two figures per model:
#   eigensolvers_runs   part 2 (whole runs): per (set, β) the time per iteration, the products ρ_F·v per iteration and |m| − m(reference solver) of every solver
#   eigensolvers_step   part 1 (one step on the same environment): time and number of products per F against F, warm (filled) and cold (open) start
const EIGEN_SOLVERS = [("subspace", :royalblue, :circle), ("block_lanczos", :seagreen, :diamond), ("dense_block_lanczos", :darkorange, :utriangle), ("dense_eigen", :crimson, :square),
                       ("arnoldi", :seagreen, :diamond), ("dense_arnoldi", :darkorange, :utriangle)]   # the last two: complex O
const EIGEN_REFERENCE = "dense_eigen"      # the solver whose m is the reference of the third panel (the first solver of the file if it has no rows)
eigen_set(r) = "($(r["chi_env"]),$(r["chi_peps"]),$(r["D"]))"
efloat(r, k) = isempty(r[k]) ? NaN : parse(Float64, r[k])

function plot_eigensolvers(rows, dir)
    rows2 = [r for r in rows if r["part"] == "2"]
    rows1 = [r for r in rows if r["part"] == "1"]
    isempty(rows2) || eigen_runs_figure(rows2, dir)
    isempty(rows1) || eigen_step_figure(rows1, dir)
end

function eigen_runs_figure(rows, dir)
    cats = sort(unique((eigen_set(r), efloat(r, "beta")) for r in rows); by = c -> (c[1], c[2]))
    xpos = Dict(c => i for (i, c) in enumerate(cats))
    ticks = (1:length(cats), ["$(c[1]) β=$(c[2])" for c in cats])
        common = (; xticks = ticks, xrotation = 40, xlims = (0.5, length(cats) + 0.5), titlefontsize = 10)
    tvals = [efloat(r, "time_s") / efloat(r, "iterations") for r in rows]
    nvals = [efloat(r, "products") / efloat(r, "iterations") for r in rows]
    (tlims, tticks), (nlims, nticks) = log_axis(tvals), log_axis(nvals)
    pt = plot(; title = "time per iteration (s)", ylabel = "s / iteration", yscale = :log10, ylims = tlims, yticks = tticks,
              legend = :right, common...)
    pn = plot(; title = "products ρ_F·v per iteration", ylabel = "products / iteration", yscale = :log10, ylims = nlims, yticks = nticks,
              legend = :right, common...)
    pm = plot(; title = "|m| − |m| of the reference solver", ylabel = "|Δm| (below 1e-16: drawn at 1e-16)", yscale = :log10, legend = :bottomright, common...)
    dmall = Float64[]
    ref = any(r -> r["solver"] == EIGEN_REFERENCE, rows) ? EIGEN_REFERENCE : first(rows)["solver"]
    solvers = [sv for sv in EIGEN_SOLVERS if any(r -> r["solver"] == sv[1], rows)]
    for (k, (name, col, mark)) in enumerate(solvers)
        rr = [r for r in rows if r["solver"] == name]
        x = [xpos[(eigen_set(r), efloat(r, "beta"))] + (k - (length(solvers) + 1) / 2) * 0.12 for r in rr]
        its = efloat.(rr, "iterations")
        scatter!(pt, x, efloat.(rr, "time_s") ./ its; color = col, marker = mark, markersize = 6, markerstrokewidth = 0, label = name)
        scatter!(pn, x, efloat.(rr, "products") ./ its; color = col, marker = mark, markersize = 6, markerstrokewidth = 0, label = name)
        dm = Float64[]
        for r in rr
            q = [z for z in rows if z["solver"] == ref && eigen_set(z) == eigen_set(r) && efloat(z, "beta") == efloat(r, "beta")]
            push!(dm, isempty(q) ? NaN : max(abs(abs(efloat(r, "m")) - abs(efloat(q[1], "m"))), 1e-16))
        end
                name == ref || (scatter!(pm, x, dm; color = col, marker = mark, markersize = 6, markerstrokewidth = 0, label = name); append!(dmall, filter(isfinite, dm)))
    end
    if !isempty(dmall)
        mlims, mticks = log_axis(dmall; low = 3, high = 3)
        plot!(pm; ylims = mlims, yticks = mticks)
    end
    fig = plot(pt, pn, pm; layout = (1, 3), size = (2100, 650), left_margin = 16mm, bottom_margin = 22mm,
               plot_title = "CTMRG3DOctant, eigensolvers of ρ_F, whole runs from the same cold start (reference of |Δm|: $ref)")
    @info "wrote $(save_figure(fig, joinpath(dir, "eigensolvers_runs.png")))"
end

# One β: the one with the most values of F
function eigen_step_figure(rows, dir)
    n_F(β) = length(unique(r["F"] for r in rows if efloat(r, "beta") == β))
    β = argmax(β -> (n_F(β), β), unique(efloat.(rows, "beta")))
    rows = [r for r in rows if efloat(r, "beta") == β]
    solvers = [sv for sv in EIGEN_SOLVERS if any(r -> r["solver"] == sv[1], rows)]
    # the ticks are the values of F, with their set
    sets = sort(unique((efloat(r, "F"), "$(r["F"])\n($(r["chi_env"]),$(r["chi_peps"]))") for r in rows))
    common = (; xlabel = "F = χenv χpeps² D (χenv, χpeps)", xscale = :log10, yscale = :log10, xticks = (first.(sets), last.(sets)), xlims = (sets[1][1] / 1.15, sets[end][1] * 1.15), titlefontsize = 10)
    (tlims, tticks), (nlims, nticks) = log_axis(efloat.(rows, "time_s")), log_axis(efloat.(rows, "products") ./ efloat.(rows, "F"))
    pt = plot(; title = "time of one P_c (s), fastest of the repetitions", ylabel = "time (s)", ylims = tlims, yticks = tticks, legend = :topleft, legendfontsize = 7, common...)
    pn = plot(; title = "products ρ_F·v per F", ylabel = "products / F", ylims = nlims, yticks = nticks, legend = false, common...)
    for (name, col, mark) in solvers, warm in ("true", "false")
        rr = sort([r for r in rows if r["solver"] == name && r["warm"] == warm]; by = r -> efloat(r, "F"))
        isempty(rr) && continue
        F = efloat.(rr, "F")
        kw = (; color = col, marker = mark, markersize = 6, markerstrokecolor = col, markerstrokewidth = 1.5, markercolor = warm == "true" ? col : :white,
              linestyle = warm == "true" ? :solid : :dash, linealpha = 0.5)
        plot!(pt, F, efloat.(rr, "time_s"); label = "$name, " * (warm == "true" ? "warm" : "cold"), kw...)
        plot!(pn, F, efloat.(rr, "products") ./ F; label = "", kw...)
    end
    fig = panel_figure([pt, pn]; layout = (1, 2), size = (1500, 650), left_margin = 8mm, bottom_margin = 12mm, top_margin = 4mm,
                       plot_title = "CTMRG3DOctant, eigensolvers of ρ_F: one step on the same environment, β = $β (filled = warm start, open = cold)", plot_titlefontsize = 12)
    @info "wrote $(save_figure(fig, joinpath(dir, "eigensolvers_step.png")))"
end

# check_ctmrg_exponent, the scan of the exponent P of the :svd projectors U·S^P. Per model the order parameter against β for every P, with BP and a reference, and its error.
# The last figure compares the models, for :svd and :oblique. Left: the P at which the order parameter equals the reference, per β, with the single best P of every scan (the smallest rms error
# over all its β, also those below βc). Right: the error with that single P, with the common best P of all models for these projectors, and with P = 1/2.
# projectors = "svd" or "oblique"; for a P that also has results with class projectors we take only those
function read_exponent(model, projectors = "svd")
    all_rows = [(; class = endswith(r["projectors"], "_class"), projectors = replace(r["projectors"], "_class" => ""), run = r["run"], pepo = r["pepo"], D_CE = parse(Int, r["D_CE"]),
                 chi_env = parse(Int, r["chi_env"]), chi_peps = parse(Int, r["chi_peps"]), beta = num(r, "beta"), P = r["P"], obs1 = efloat(r, "obs1"), obs2 = efloat(r, "obs2"), eps_last = efloat(r, "eps_last"))
                for r in check_rows("check_ctmrg_exponent", model)]
    rows = filter(r -> r.projectors == projectors, all_rows)
    key(r) = (r.pepo, r.D_CE, r.P)
    with_class = key.(filter(r -> r.class, rows))
    return filter(r -> r.class || r.P == "BP" || !(key(r) in with_class), rows)
end

# linear interpolation of y(x) at x0 (x increasing); nothing outside the range
function interpolate(x, y, x0)
    k = findfirst(i -> x[i] <= x0 <= x[i+1], 1:length(x)-1)
    k === nothing && return nothing
    return y[k] + (x0 - x[k]) / (x[k+1] - x[k]) * (y[k+1] - y[k])
end

# the order parameter of one β of a scan at P (nothing outside its P)
m_at(x, P) = interpolate(first.(x.pts), last.(x.pts), P)
# the rms error of a scan with one P for all β, and the number of β
function rms_error(scan, P)
    d = [m - x.ref for x in scan.table if isfinite(x.ref) for m in (m_at(x, P),) if m !== nothing]
    return isempty(d) ? NaN : sqrt(sum(abs2, d) / length(d)), length(d)
end
# The single best P of these scans: the smallest mean of the squared rms errors, so every model has the same weight. Only the P that the scans have at the most β count
function single_P(scans)
    e = [(P, [rms_error(s, P) for s in scans]) for P in EXPONENT_FIT_P]
    n = maximum(sum(last, r) for (_, r) in e)
    e = filter(((_, r),) -> sum(last, r) == n, e)
    return e[argmin([sum(x[1]^2 for x in r) for (_, r) in e])][1]
end

# the P with order parameter ref, for increasing (P, order parameter) points; nothing when ref lies outside the scan
function best_P(ps, os, ref)
    k = findfirst(i -> os[i] <= ref <= os[i+1] && os[i+1] > os[i], 1:length(ps)-1)
    k === nothing && return nothing
    return ps[k] + (ref - os[k]) / (os[k+1] - os[k]) * (ps[k+1] - ps[k])
end

# The scan of one model at the smallest dims: per β the converged points with 0 < P < Inf, the reference and the best P; and the figure
function exponent_figure(model, D, pepo, rows; projectors = "svd")
    m = model_settings("$(model)_D$D")
    scan = filter(r -> r.P != "BP", rows)
    isempty(scan) && return nothing
    order(r) = order_parameter(m, r.obs1, r.obs2)
    dims_of(r) = (r.chi_env, r.chi_peps)
    all_dims = sort(unique(dims_of.(scan)))
    dims = all_dims[1]
    bp = Dict(r.beta => order(r) for r in newest_rows(r -> r.beta, filter(r -> r.P == "BP", rows)))
    # the reference: the QMC (tfim_g0: the magnetization of Talapov and Blöte), NaN at a β without QMC
    reference = model_reference(m)
    vb = reference !== nothing ? Dict{Float64, Float64}() : Dict(r.beta => order(r) for r in newest_rows(r -> r.beta, filter(r -> r.case == EXPONENT_REFERENCE_CASE && r.D_CE == D && r.pepo == pepo && !occursin("failed", r.check), read_results("comparing_algorithms", model))))
    ref(β) = reference === nothing ? get(vb, β, NaN) : something(reference.value(β), NaN)
    title = "$model, $pepo, :$projectors, (χenv, χpeps, D_CE) = ($(dims[1]), $(dims[2]), $D)"
    p1 = plot(; title, titlefontsize = 10, xlabel = "β", ylabel = "order parameter", legend = :outerright, legendfontsize = 6)
    p2 = plot(; title = "Error", titlefontsize = 10, xlabel = "β", ylabel = "order parameter - reference", legend = false)
    ps = sort(unique(parse(Float64, r.P) for r in scan))
    P_label(P) = isinf(P) ? "∞" : string(P)
    points = Dict{Float64, Vector{Tuple{Float64, Float64}}}()
    for (i, P) in enumerate(ps), d in all_dims
        c = sort(newest_rows(r -> r.beta, filter(r -> parse(Float64, r.P) == P && dims_of(r) == d, scan)); by = r -> r.beta)
        isempty(c) && continue
        color = P == 0 ? :black : cgrad(:turbo)[0.05 + 0.9 * (i - 1) / max(length(ps) - 1, 1)]
        ok = filter(r -> r.eps_last <= EXPONENT_MAX_EPS, c)
        bad = filter(r -> !(r.eps_last <= EXPONENT_MAX_EPS), c)
        small = d == dims
        style = small ? (; marker = :circle, markersize = 3) : (; marker = :utriangle, markersize = 4, markercolor = :white, markerstrokecolor = color, linestyle = :dot)
        for (p, f) in ((p1, order), (p2, r -> order(r) - ref(r.beta)))
            # no error at a β without a reference; the line then goes on to the next β
            good, crosses = p === p1 ? (ok, bad) : (filter(r -> isfinite(ref(r.beta)), ok), filter(r -> isfinite(ref(r.beta)), bad))
            isempty(good) || plot!(p, [r.beta for r in good], f.(good); color, style..., label = "P = $(P_label(P))" * (c[1].class ? ", class" : "") * (small ? "" : ", ($(d[1]), $(d[2]))"))
            isempty(crosses) || scatter!(p, [r.beta for r in crosses], f.(crosses); color, marker = :xcross, markersize = 4, label = isempty(ok) ? "P = $(P_label(P))$(c[1].class ? ", class" : "") (not converged)" : "")
        end
        small && 0 < P < Inf && foreach(r -> push!(get!(points, r.beta, Tuple{Float64, Float64}[]), (P, order(r))), ok)
    end
    b = sort([x for x in bp if haskey(points, x[1])]; by = first)
    plot!(p1, first.(b), last.(b); color = :gray, linestyle = :dash, label = "BP")
    b = filter(x -> isfinite(ref(x[1])), b)
    plot!(p2, first.(b), last.(b) .- ref.(first.(b)); color = :gray, linestyle = :dash, label = "")
    βs = sort(collect(keys(points)))
    reference === nothing ? plot!(p1, βs, ref.(βs); color = :black, linewidth = 2, label = "VbPEPS") :
                            plot!(p1, reference_line(m, reference, βs[1], βs[end])...; color = :black, linewidth = 2, label = m.exact ? "Exact" : reference.label)
    hline!(p2, [0.0]; color = :black, label = "")
    foreach(p -> vline!(p, [m.beta_c]; color = :gray, linestyle = :dot, label = ""), (p1, p2))
    # limits from the converged points: a point that did not converge can lie far outside
    lims(v) = isempty(v) ? (0.0, 1.0) : (minimum(v) - 0.05 * (maximum(v) - minimum(v) + 1.0e-3), maximum(v) + 0.05 * (maximum(v) - minimum(v) + 1.0e-3))
    β_max = get(EXPONENT_BETA_MAX, model, maximum(βs))
    foreach(p -> plot!(p; xlims = (minimum(βs) - 0.001, β_max + 0.001)), (p1, p2))
    plot!(p1; ylims = lims([o for β in βs if β <= β_max for (_, o) in points[β]]))
    plot!(p2; ylims = lims(filter(isfinite, [o - ref(β) for β in βs for (_, o) in points[β]])))
    fig = panel_figure([p1, p2]; layout = grid(1, 2, widths = [0.56, 0.44]), size = (1300, 480), left_margin = 8mm, bottom_margin = 6mm)
    @info "wrote $(save_figure(fig, joinpath(check_dir("check_ctmrg_exponent", model), "exponent_$(projectors == "svd" ? "" : projectors * "_")D$(D)_$pepo.png")))"
    table = map(βs) do β
        pts = sort(points[β])
        (; β, t = β / m.beta_c, pts, ref = ref(β), bp = get(bp, β, NaN), P = β > m.beta_c && isfinite(ref(β)) ? best_P(first.(pts), last.(pts), ref(β)) : nothing)
    end
    return (; name = model, model = "$model, D_CE $D, $projectors", projectors, exact = m.exact, table)
end

function plot_exponent()
    models = models_with_results(check_task("check_ctmrg_exponent"))
    isempty(models) && return @warn "check_ctmrg_exponent: no data (copy it from Hortense first)"
    scans = Any[]
    for model in models, projectors in ("svd", "oblique")
        rows = read_exponent(model, projectors)
        for (D, pepo) in sort(unique((r.D_CE, r.pepo) for r in rows))
            scan = exponent_figure(model, D, pepo, filter(r -> r.D_CE == D && r.pepo == pepo, rows); projectors)
            scan === nothing || push!(scans, scan)
        end
    end
    isempty(scans) && return nothing
    single = [single_P([s]) for s in scans]
    of(projectors) = filter(i -> scans[i].projectors == projectors, eachindex(scans))
    common = Dict(p => single_P(scans[of(p)]) for p in ("svd", "oblique") if !isempty(of(p)))
    names = unique(s.name for s in scans)
    color(s) = palette(:default)[findfirst(==(s.name), names)]
    P_text(P) = string(round(P; digits = 3))
    β_range = extrema(x.t for s in scans for x in s.table)
    p1 = plot(; xlabel = "β/βc", ylabel = "best P", legend = :outerright, legendfontsize = 6, title = "Best P per β (points), one P (lines)", xlims = β_range .+ (-0.01, 0.01))
    for (i, s) in enumerate(scans)
        c = [(x.t, x.P) for x in s.table if x.P !== nothing]
        svd = s.projectors == "svd"
        hline!(p1, [single[i]]; color = color(s), linestyle = svd ? :solid : :dash, label = "")
        scatter!(p1, first.(c), last.(c); color = svd ? color(s) : :white, marker = svd ? :circle : :diamond, markersize = 4, markerstrokecolor = color(s), markerstrokewidth = 1.2,
                 label = "$(s.model): P = $(P_text(single[i]))")
    end
    for (projectors, linestyle) in (("svd", :solid), ("oblique", :dash))
        length(of(projectors)) > 1 && hline!(p1, [common[projectors]]; color = :black, linestyle, label = "common, $projectors: P = $(P_text(common[projectors]))")
    end
    # one panel per kind of projectors: |error| with its own single P, with the common P and with P = 1/2
    panels = map(filter(p -> haskey(common, p), ["svd", "oblique"])) do projectors
        p = plot(; xlabel = "β/βc", ylabel = "|error|, order parameter", yscale = :log10, ylims = (1.0e-5, 1.0), legend = :outerright, legendfontsize = 6, title = ":$projectors", xlims = β_range .+ (-0.01, 0.01))
        for i in of(projectors), (P, linestyle, marker, name) in ((single[i], :solid, :circle, "its best P"), (common[projectors], :dash, :none, "common P"), (0.5, :dot, :none, "P"))
            # one model: its best P is also the common one
            name == "common P" && length(of(projectors)) == 1 && continue
            s = scans[i]
            e = [(x.t, max(abs(m - x.ref), 1.0e-5)) for x in s.table if isfinite(x.ref) for m in (m_at(x, P),) if m !== nothing]
            plot!(p, first.(e), last.(e); color = color(s), linestyle, marker, markersize = 3, label = "$(s.name), $name = $(P_text(P)): rms $(round(rms_error(s, P)[1]; sigdigits = 2))")
        end
        vline!(p, [1.0]; color = :gray, linestyle = :dot, label = "")
        p
    end
    fig = panel_figure([p1; panels]; layout = (1, 1 + length(panels)), size = (720 * (1 + length(panels)), 480), left_margin = 8mm, bottom_margin = 6mm)
    @info "wrote $(save_figure(fig, joinpath(DATA_DIR, "checks", "ctmrg", "check_ctmrg_exponent", "exponent_best_P.png")))"
    # the numbers; the P of g = 0 with the same projectors is a prediction for the other models
    for (i, s) in enumerate(scans)
        k = findfirst(r -> r.exact && r.projectors == s.projectors, scans)
        P0 = k === nothing ? NaN : single[k]
        rms(P) = isnan(P) ? NaN : round(rms_error(s, P)[1]; sigdigits = 4)
        println("$(s.model): rms error over $(rms_error(s, single[i])[2]) β with its best P = $(single[i]) $(rms(single[i])), common P = $(common[s.projectors]) $(rms(common[s.projectors])), ",
                "P of g = 0 = $P0 $(rms(P0)), P = 1/2 $(rms(0.5))")
    end
end

# check_ctmrg_octant_versions: the order parameter and its difference with the reference for every version of the octant at the same (χenv, χpeps), with BP and with lead at the larger set of
# comparing_algorithms on the same PEPO. The legend has the core hours of the contraction; the evolution of the PEPO is the same for all. The general octant lies on top of lead, so it gets plus markers without a line.
const OCTANT_VERSIONS = [("octantleadweighted", "Lead", :purple, :circle), ("octantsigmaweighted", "Sigma weighted", :teal, :circle), ("octantunweighted", "Unweighted", :darkorange, :circle),
                         ("octantgeneral", "General (no symmetry)", :royalblue, :cross), ("octantfull", "Full cube", :crimson, :circle)]
function plot_octant_versions(check, model)
    m, rows = model_settings(model), filter(r -> isfinite(r.obs1), read_results(check_task(check), model))
    newest(rs) = sort(newest_rows(r -> round(r.beta; digits = 8), rs); by = r -> r.beta)
    order(r) = order_parameter(m, r.obs1, r.obs2)
    ref = model_reference(m)
    difference(r) = (v = ref.value(r.beta); v === nothing ? NaN : order(r) - v)
    for (D, pepo, d) in sort(unique((r.D_CE, r.pepo, dims(r)) for r in rows if r.algorithm != "BP"))
        here = filter(r -> r.D_CE == D && r.pepo == pepo, rows)
        βs = sort(unique(r.beta for r in here if dims(r) == d))
        X = x_axis(m, βs)
        curves = Any[(; label = "BP", rows = newest(filter(r -> r.algorithm == "BP" && r.beta in βs, here)), style = (; color = :gray, linestyle = :dash))]
        for (case, name, color, marker) in OCTANT_VERSIONS
            rs = newest(filter(r -> r.case == case && dims(r) == d, here))
            look = marker === :cross ? (; marker, markersize = 6, markerstrokecolor = color, markerstrokewidth = 1.5, linewidth = 0) : (; marker, markersize = 3, markerstrokewidth = 0)
            isempty(rs) || push!(curves, (; label = "$name: $(hours_text(core_hours(rs))) core h", rows = rs, style = (; color, look...)))
        end
        # lead at the newest larger set of the comparison
        big = filter(r -> r.case == "octantleadweighted" && r.D_CE == D && r.pepo == pepo && isfinite(r.obs1) && any(β -> isapprox(β, r.beta; atol = 1.0e-9), βs) && dims(r) > d, read_results("comparing_algorithms", model))
        if !isempty(big)
            d2 = dims(big[argmax([r.run for r in big])])
            rs = newest(filter(r -> dims(r) == d2, big))
            push!(curves, (; label = "Lead at $d2: $(hours_text(core_hours(rs))) core h", rows = rs, style = (; color = :purple, linestyle = :dot, marker = :utriangle, markersize = 3, markerstrokewidth = 0)))
        end
        p1 = plot(; xlabel = "β", ylabel = order_label(m), title = "$model, D_CE = $D, (χenv, χpeps) = $d", legend = :bottomright, legendfontsize = 7)
        p2 = plot(; xlabel = "β", ylabel = "$(order_label(m)) - $(ref.label)", title = "Difference with $(ref.label)", legend = false)
        plot!(p1, broken_line(X, reference_line(m, ref, βs[1], βs[end])...)...; color = :black, linewidth = 1.5, label = ref.label)
        hline!(p2, [0.0]; color = :black, linewidth = 1.5, label = "")
        for c in curves, (p, y) in ((p1, order), (p2, difference))
            isempty(c.rows) && continue
            x, ys = [r.beta for r in c.rows], y.(c.rows)
            plot!(p, broken_line(X, x, ys)...; c.label, c.style...)
            bad = findall(crossed, c.rows)
            isempty(bad) || scatter!(p, X.f.(x[bad]), ys[bad]; color = c.style.color, marker = :xcross, markersize = 5, label = "")
        end
        for p in (p1, p2)
            vline!(p, [X.f(m.beta_c)]; color = :gray, linestyle = :dot, label = p === p1 ? "βc" : "")
            mark_break!(p, X)
        end
        @info "wrote $(save_figure(panel_figure([p1, p2]; layout = (1, 2), size = (1400, 540), margin = 5mm, left_margin = 12mm, top_margin = 7mm), joinpath(check_dir(check, model), "octant_versions_D$(D)_$(pepo)_$(d[1])_$(d[2]).png")))"
        octant_versions_table("$model, D_CE $D, $pepo, $d", here, d, newest, order, ref)
    end
    return nothing
end
# the β axis with its break (//) in a finished panel
function mark_break!(p, X)
    plot!(p; xticks = X.ticks, xlims = X.lims)
    X.xbreak === nothing && return p
    vline!(p, [X.xbreak]; color = :gray, linewidth = 0.5, label = "")
    return annotate!(p, X.xbreak, ylims(p)[1], text("//", 12, :black))
end
# the order parameter of lead, and of the other versions minus lead
function octant_versions_table(name, rows, d, newest, order, ref)
    of = [(title, Dict(r.beta => r for r in newest(filter(r -> r.case == case && dims(r) == d, rows)))) for (case, title, _, _) in OCTANT_VERSIONS]
    lead = of[1][2]
    isempty(lead) && return nothing
    println("$name: the order of lead, the other versions minus lead (* = not converged), and the reference")
    println(rpad("β", 8), lpad("Lead", 12), (lpad(title, 24) for (title, _) in of[2:end])..., lpad(ref.label, 15))
    star(r) = r.converged === true ? " " : "*"
    for β in sort(collect(keys(lead)))
        v = ref.value(β)
        println(rpad(β, 8), @sprintf("%11.6f", order(lead[β])), star(lead[β]), (haskey(t, β) ? lpad(@sprintf("%+.1e", order(t[β]) - order(lead[β])) * star(t[β]), 24) : lpad("-", 24) for (_, t) in of[2:end])...,
                lpad(v === nothing ? "-" : @sprintf("%.5f", v), 15))
    end
    return nothing
end

# check_ctmrg_real_complex: one figure per PEPO. Left the time per step against the set, for every algorithm (colour) and version of the PEPO (line style); right the rms over β of the order parameter minus that
# of the complex version with the same algorithm and set. BP has no set and stands on the left.
const PEPO_VERSIONS = [("complex", "complex", :solid, :circle), ("real", "real part", :dash, :diamond), ("nosym", "real, no cube symmetry", :dot, :utriangle)]
const REAL_COMPLEX_CASES = [("bp", "BP", :gray45), ("svdclass_P05", "svd, class (P = 0.5)", :darkorange), ("octantleadweighted", "octant", :seagreen), ("octantgeneral", "octant (general)", :royalblue)]
function plot_real_complex(check, model)
    m = model_settings(model)
    all_rows = newest_rows(r -> (r.case, r.pepo, r.D_CE, r.chi_env, r.chi_peps, r.beta), filter(r -> isfinite(r.obs1), read_results(check_task(check), model)))
    for (pepo, D_CE) in sort(unique((r.pepo, r.D_CE) for r in all_rows))
        rows = filter(r -> (r.pepo, r.D_CE) == (pepo, D_CE), all_rows)
        sets = sort(filter(s -> s[1] > 0, unique((r.chi_env, r.chi_peps) for r in rows)); by = s -> (s[1] * s[2]^2, s))
        x_of(s) = s[1] == 0 ? 0 : findfirst(==(s), sets)
        curve(case, version) = Dict(s => Dict(r.beta => r for r in rows if r.case == "$(case)_$version" && (r.chi_env, r.chi_peps) == s) for s in [(0, 0); sets])
        floor_y = 1.0e-13
        times, diffs = [], []
        for (case, _, color) in REAL_COMPLEX_CASES
            reference = curve(case, "complex")
            for (version, _, linestyle, marker) in PEPO_VERSIONS
                c = curve(case, version)
                here = filter(s -> !isempty(c[s]), [(0, 0); sets])
                isempty(here) && continue
                style = (; color, linestyle, marker, markersize = 4, markerstrokewidth = 0)
                push!(times, (; x = x_of.(here), y = [sum(r.time_ctmrg_s for r in values(c[s])) / sum(r.iterations for r in values(c[s])) for s in here], style))
                version == "complex" && continue
                rms = map(here) do s
                    βs = intersect(keys(c[s]), keys(reference[s]))
                    Δ = [order_parameter(m, c[s][β].obs1, c[s][β].obs2) - order_parameter(m, reference[s][β].obs1, reference[s][β].obs2) for β in βs]
                    isempty(Δ) ? NaN : max(sqrt(sum(abs2, Δ) / length(Δ)), floor_y)
                end
                push!(diffs, (; x = x_of.(here), y = rms, style))
            end
        end
        common = (; xlabel = "(χenv, χpeps)", xticks = (0:length(sets), ["BP"; ["($(s[1]),$(s[2]))" for s in sets]]), xlims = (-0.3, length(sets) + 0.3), yscale = :log10)
        panels = map((("time per step (s)", times), ("rms of the difference in the order parameter with the complex version", diffs))) do (title, curves)
            ylims, yticks = log_axis(reduce(vcat, [c.y for c in curves]; init = Float64[]); low = 2, high = 2)
            p = plot(; title, titlefontsize = 11, ylims, yticks, common...)
            foreach(c -> plot!(p, c.x, c.y; c.style..., label = ""), curves)
            p
        end
        entries = [[(label, (; color, linewidth = 4)) for (case, label, color) in REAL_COMPLEX_CASES if any(r -> startswith(r.case, case * "_"), rows)];
                   [(label, (; color = :black, linestyle)) for (version, label, linestyle, _) in PEPO_VERSIONS if any(r -> endswith(r.case, "_" * version), rows)]]
        fig = legend_figure(collect(panels), entries, 1, 2; title = "versions of the PEPO, $model, D_CE = $D_CE", size = (1150, 480))
        @info "wrote $(save_figure(fig, joinpath(check_dir(check, model), "real_complex_D$(D_CE)_$pepo.png")))"
    end
end

# check_ctmrg_west_updates: one row of three panels per (set, projectors): |m|, the CTMRG3D time and the number of West updates (partial_ctmrgstep calls)
# against β, one line per west_updates; one figure per kind of projectors (xcross = not converged: stopped by the iteration cap, the stagnation stop or the time limit)
function plot_west_updates(rows, dir)
    for proj in CHECK_PROJECTORS
        any(r -> r["projectors"] == proj, rows) && west_updates_figure(rows, dir, proj)
    end
end
function west_updates_figure(rows, dir, proj)
    panels = []
    for s in unique(setname.(rows))
        sel = [r for r in rows if setname(r) == s && r["projectors"] == proj]
        isempty(sel) && continue
        βs = sort(unique(num.(sel, "beta")))
        p1 = plot(; title = "$s :$proj: |m|", xlabel = "β", ylabel = "|m|", legend = :topleft, titlefontsize = 9)
        plot_ising_references!(p1, minimum(βs) - 0.01, maximum(βs) + 0.01; mc_csv = "")
        p2 = plot(; title = "$s :$proj: CTMRG3D time (s)", xlabel = "β", legend = false, titlefontsize = 9, ylims = (0, 1.1 * maximum(num.(sel, "t_ctm_s"))))
        p3 = plot(; title = "$s :$proj: West updates (partial_ctmrgstep calls)", xlabel = "β", legend = false, titlefontsize = 9, ylims = (0, 1.1 * maximum(num.(sel, "partial_steps"))))
        for (k, w) in enumerate(unique(getindex.(sel, "west_updates")))
            rr = sort([r for r in sel if r["west_updates"] == w]; by = r -> num(r, "beta"))
            nc = [r["status"] != "converged" for r in rr]
            x = num.(rr, "beta")
            for (p, y) in ((p1, abs.(num.(rr, "m"))), (p2, num.(rr, "t_ctm_s")), (p3, num.(rr, "partial_steps")))
                plot!(p, x, y; color = k, marker = :circle, markersize = 5, markerstrokewidth = 0, label = "west_updates = $w")
                any(nc) && scatter!(p, x[nc], y[nc]; color = k, markershape = :xcross, markersize = 5, markerstrokewidth = 1, label = "")
            end
        end
        push!(panels, p1, p2, p3)
    end
    fig = plot(panels...; layout = (length(panels) ÷ 3, 3), size = (1600, 400 * length(panels) ÷ 3), left_margin = 6mm, bottom_margin = 6mm)
    @info "wrote $(save_figure(fig, joinpath(dir, "west_updates_$proj.png")))"
end

# The three checks of check_vbpeps_versions.jl: check_vbpeps_versions (versions_*), check_vbpeps_starts (starts_*) and check_vbpeps_diff_env (diff_env, the extra term of the gradient).
# The runs of ours are in the folder of the versions; the other two take them from there, if they do not have their own.
# A run is correct if its f is within VERSION_TOL of the reference: the lowest f that at least two runs reach and that new environments confirm.
# versions and starts, one figure per (χenv, χpeps): the order parameter of every run, the number of correct runs, the core hours per correct run (all runs of a variant, divided by the number of correct ones)
# and |f - reference| during the optimization at VERSION_TRACE_BETA; the versions also the time per cost-function call and the time of the compilation.
const VERSION_NAMES = [("sander", "Sander (PEPSKit)", :gray45), ("lander", "Lander (BetterPEPSKit)", :darkorange), ("lander_bp", "Lander, BP start", :royalblue), ("ours", "ours", :seagreen),
                       ("sander_term", "Sander, extra term", :gray45), ("lander_term", "Lander, extra term", :darkorange), ("ours_term", "ours, extra term", :royalblue)]
const START_NAMES = [("ours", "BP", :seagreen), ("start_nishino", "Nishino-Okunishi", :royalblue), ("start_ones", "ones", :purple), ("start_k0", "random", :darkorange),
                     ("start_k1", "random, 1 step", :firebrick), ("start_k20", "random, 20 steps", :gray45)]
const TERM_NAMES = [("ours", "without the extra term", :seagreen), ("ours_term", "with the extra term", :darkorange)]
const VERSION_TOL = 1.0e-5
const VERSION_TRACE_BETA = Dict("tfim_g0" => 0.2225, "bh_b" => 0.515, "ising_tri" => 0.165)

# the rows of a file of these checks as named tuples, with those of ours. A set with a single β was only a test, so we leave it out
function version_rows(check, model, file = "results.csv")
    number(r, k) = something(tryparse(Float64, get(r, k, "")), NaN)
    function rows_of(c)
        path = joinpath(check_dir(c, model), file)
        isfile(path) || return NamedTuple[]
        return [(; version = String(r["version"]), set = (Int(number(r, "chi_env")), Int(number(r, "chi_peps"))), (Symbol(k) => k in ("converged", "timed_out") ? Float64(r[k] == "true") : number(r, k) for k in keys(r) if !(k in ("run", "version", "check")))...)
                for r in read_rows(path)]
    end
    rows = rows_of(check)
    any(r -> r.version == "ours", rows) || append!(rows, filter(r -> r.version == "ours", rows_of("check_vbpeps_versions")))
    return rows
end
several_betas(rows) = filter(s -> length(unique(r.beta for r in rows if r.set == s)) > 1, unique(r.set for r in rows))

# the lowest verified f that at least two runs share (classical Ising model: only within the bounds of check_f); NaN if there is none
function version_reference(m, rows)
    possible(r) = !(m.kind === :ising && m.g == 0) || is_triangular(m) || isempty(check_f(r.beta, r.f))
    fs = sort([r.f for r in rows if isfinite(r.f) && abs(r.f_fresh - r.f) <= VERSION_TOL && possible(r)])
    i = findfirst(i -> fs[i + 1] - fs[i] <= VERSION_TOL, 1:(length(fs) - 1))
    return i === nothing ? NaN : fs[i]
end

minutes_or_hours(s) = s < 60 ? @sprintf("%.0f s", s) : s < 3600 ? @sprintf("%.0f min", s / 60) : @sprintf("%.1f h", s / 3600)
median_of(v) = sort(v)[(end + 1) ÷ 2]

# names: (variant, label, colour); tag: of the file; timing: also the panels of the time per call and of the compilation
function plot_vbpeps_variants(check, model, names, tag, title; timing = false)
    m, trace_β = model_settings(model), VERSION_TRACE_BETA[model]
    rows, traces = version_rows(check, model), version_rows(check, model, "results_traces.csv")
    # only the sets with at least two of these variants
    number(s) = count(v -> any(r -> r.version == v[1] && r.set == s, rows), names)
    sets = sort(filter(s -> number(s) >= 2, several_betas(rows)); by = s -> s[1] * s[2]^2)
    isempty(sets) && return @warn "$check: nothing to compare for $model"
    versions = [v for v in names if any(r -> r.version == v[1] && r.set in sets, rows)]
    ref_line = model_reference(m)
    short = [replace(v[2], " (" => "\n(", ", " => "\n", "-O" => "-\nO") for v in versions]
    bars = (; xticks = (eachindex(versions), short), xlims = (0.5, length(versions) + 0.5), legend = false)
    hours(rr) = sum(r.time_s * r.cores for r in rr; init = 0.0) / 3600
    for set in sets
        here = filter(r -> r.set == set, rows)
        βs = sort(unique(r.beta for r in here))
        X = x_axis_last(m, βs)
        ref = Dict(β => version_reference(m, filter(r -> r.beta == β, here)) for β in βs)
        correct(r) = abs(r.f - ref[r.beta]) <= VERSION_TOL
        judged = filter(r -> isfinite(ref[r.beta]), here)
        # a lower f than every run of ours: then our runs are not the best ones, or the reference itself is wrong
        for β in βs
            best = minimum((r.f for r in here if r.beta == β && r.version == "ours" && isfinite(r.f)); init = Inf)
            isfinite(best) && ref[β] < best - VERSION_TOL && @warn "$check $set β = $β: the reference $(ref[β]) is below the lowest f of ours, $best"
        end
        missing_ref = [β for β in βs if isnan(ref[β])]
        isempty(missing_ref) || @warn "$check $set: no reference at β = $(join(missing_ref, ", ")), so these β do not count"

        # the order parameter of every run, the variants next to each other at every β
        p_m = plot(; title = "every run (cross: wrong f)", xlabel = "β", ylabel = order_label(m), ylims = (-0.03, 1.03) .* order_max(m))
        ref_line === nothing || plot!(p_m, broken_line(X, reference_line(m, ref_line, minimum(βs), maximum(βs))...)...; color = :black, label = ref_line.label)
        for (k, (v, label, color)) in enumerate(versions), (ok, marker) in ((true, (; markershape = :circle, markersize = 3, markerstrokewidth = 0)), (false, (; markershape = :xcross, markersize = 2.5, markerstrokewidth = 1)))
            rr = filter(r -> r.version == v && isfinite(r.m) && correct(r) == ok, here)
            shift = (k - (length(versions) + 1) / 2) * 0.006 * (X.lims[2] - X.lims[1])
            scatter!(p_m, [X.f(r.beta) + shift for r in rr], [min(abs(r.m), 1.0) for r in rr]; color, marker..., label = ok ? label : "")
        end
        mark_break!(p_m, X)

        # the number of correct runs as a table: a row per variant, a column per β
        runs(v, β) = filter(r -> r.version == v && r.beta == β, judged)
        fraction = [(rr = runs(v[1], β); isempty(rr) ? NaN : count(correct, rr) / length(rr)) for v in versions, β in βs]
        p_c = heatmap(eachindex(βs), eachindex(versions), fraction; title = "correct runs", xlabel = "β", xticks = (eachindex(βs), string.(βs)), yticks = (eachindex(versions), short), yflip = true,
                      color = cgrad([:indianred1, :khaki1, :palegreen3]), clims = (0, 1), colorbar = false, legend = false, grid = false, tickfontsize = 7, xrotation = 45)
        for (i, v) in enumerate(versions), (j, β) in enumerate(βs)
            rr = runs(v[1], β)
            isempty(rr) || annotate!(p_c, j, i, text("$(count(correct, rr))/$(length(rr))", 8))
        end

        # the core hours per correct run
        println("\n===== $check: $model $set =====")
        println(rpad("variant", 26), rpad("correct", 12), rpad("spread of |m|", 16), rpad("core h", 10), rpad("per correct run", 18), "compilation")
        compile = [maximum((r.compile_s for r in rows if r.version == v[1] && isfinite(r.compile_s)); init = 0.0) for v in versions]
        costs = map(enumerate(versions)) do (k, (v, label, _))
            jv = filter(r -> r.version == v, judged)
            n = count(correct, jv)
            spread = [maximum(ms) - minimum(ms) for β in βs for ms in ([abs(r.m) for r in jv if r.beta == β && isfinite(r.m)],) if length(ms) > 1]
            println(rpad(label, 26), rpad("$n of $(length(jv))", 12), rpad(isempty(spread) ? "-" : @sprintf("%.1e", maximum(spread)), 16), rpad(@sprintf("%.2f", hours(jv)), 10),
                    rpad(n == 0 ? "-" : @sprintf("%.3f", hours(jv) / n), 18), compile[k] > 0 ? minutes_or_hours(compile[k]) : "-")
            n == 0 ? NaN : hours(jv) / n
        end
        ylims, yticks = log_axis(costs; low = 3, high = 2)
        p_h = plot(; title = "core hours per correct run", yscale = :log10, ylims, yticks, bars...)
        for (k, v) in enumerate(versions)
            isnan(costs[k]) || bar!(p_h, [k], [costs[k]]; color = v[3], linewidth = 0, bar_width = 0.6, fillto = ylims[1])
            annotate!(p_h, k, isnan(costs[k]) ? 1.6 * ylims[1] : 1.05 * costs[k], text(isnan(costs[k]) ? "none correct" : string(round(costs[k]; sigdigits = 2)), 8, :bottom))
        end

        # f against the time, of every seed
        error_of(r) = max(abs(r.f - ref[trace_β]), 1.0e-9)
        tr = haskey(ref, trace_β) && isfinite(ref[trace_β]) ? filter(r -> r.set == set && r.beta == trace_β && r.time_s > 0 && isfinite(r.f) && r.version in first.(versions), traces) : []
        xlims, xticks = log_axis([r.time_s for r in tr]; low = 1.1, high = 1.1)
        ylims, yticks = log_axis([error_of(r) for r in tr])
        p_f = plot(; title = "|f − reference| at β = $trace_β", xlabel = "time (s)", xscale = :log10, yscale = :log10, xlims, xticks, ylims, yticks)
        for (v, _, color) in versions, s in unique(r.seed for r in tr if r.version == v)
            c = filter(r -> r.version == v && r.seed == s, tr)
            plot!(p_f, [r.time_s for r in c], error_of.(c); color, linewidth = 1, alpha = 0.6, label = "")
        end
        isempty(tr) || hline!(p_f, [VERSION_TOL]; color = :black, linestyle = :dot, label = "")

        panels = [p_m, p_c, p_h, p_f]
        if timing
            # the time per call of all sets
            percall(v, s) = [r.time_s / r.calls for r in rows if r.set == s && r.version == v && r.calls > 1]
            ylims, yticks = log_axis([median_of(t) for v in versions for s in sets for t in (percall(v[1], s),) if !isempty(t)])
            p_t = plot(; title = "time per call (s), median", xlabel = "(χenv, χpeps)", yscale = :log10, ylims, yticks, xticks = (eachindex(sets), ["($(s[1]),$(s[2]))" for s in sets]), xlims = (0.7, length(sets) + 0.3))
            for (v, label, color) in versions
                ks = [k for k in eachindex(sets) if !isempty(percall(v, sets[k]))]
                plot!(p_t, ks, [median_of(percall(v, sets[k])) for k in ks]; color, marker = :circle, markersize = 4, markercolor = color, markerstrokewidth = 0, label)
            end
            p_w = plot(; title = "time of the compilation (min)", ylims = (0, 1.25 * maximum(compile) / 60 + 0.1), bars...)
            for (k, v) in enumerate(versions)
                bar!(p_w, [k], [compile[k] / 60]; color = v[3], linewidth = 0, bar_width = 0.6)
                annotate!(p_w, k, compile[k] / 60, text(@sprintf("%.1f", compile[k] / 60), 8, :bottom))
            end
            push!(panels, p_t, p_w)
        end
        entries = [[(label, (; color, linewidth = 4)) for (_, label, color) in versions]; ref_line === nothing ? [] : [(ref_line.label, (; color = :black, linewidth = 1))]]
        cols = length(panels) ÷ 2
        fig = legend_figure(panels, entries, 2, cols; title = "$title, $model, (χenv, χpeps) = $set", size = (480 * cols, 840))
        @info "wrote $(save_figure(fig, joinpath(mkpath(check_dir(check, model)), "$(tag)_$(set[1])_$(set[2]).png")))"
    end
end

# The extra term of the gradient, one row per (χenv, χpeps): the order parameter with and without it, the differences of f and of the order parameter between the two runs with the same seed
# (open: one of the two runs did not converge), and the median time of a run
function plot_vbpeps_diff_env(check, model)
    m, rows = model_settings(model), version_rows(check, model)
    (without, with) = first.(TERM_NAMES)
    sets = sort(several_betas(filter(r -> r.version == with, rows)); by = s -> s[1] * s[2]^2)
    isempty(sets) && return @warn "$check: no runs with the extra term for $model"
    ref_line, floor_d, panels = model_reference(m), 1.0e-16, []
    differences = [("|Δf|", :royalblue, (a, b) -> abs(a.f - b.f)), ("|Δ$(order_label(m))|", :firebrick, (a, b) -> abs(abs(a.m) - abs(b.m)))]
    for set in sets
        runs = Dict((r.version, r.beta, r.seed) => r for r in rows if r.set == set && r.version in (without, with) && isfinite(r.f))
        pairs = [(runs[(without, β, seed)], r) for ((v, β, seed), r) in runs if v == with && haskey(runs, (without, β, seed))]
        isempty(pairs) && continue
        βs = sort(unique(r.beta for (r, _) in pairs))
        X = x_axis_last(m, βs)
        p1 = plot(; title = "($(set[1]),$(set[2])): order parameter", xlabel = "β", ylabel = order_label(m))
        ref_line === nothing || plot!(p1, broken_line(X, reference_line(m, ref_line, minimum(βs), maximum(βs))...)...; color = :black, label = ref_line.label)
        # with: an open circle, and in it without: a small dot
        for (k, marker) in ((2, (; markersize = 5, markercolor = :white, markerstrokewidth = 1.5)), (1, (; markersize = 2.5, markerstrokewidth = 0)))
            _, label, color = TERM_NAMES[k]
            scatter!(p1, [X.f(x[k].beta) for x in pairs], [min(abs(x[k].m), 1.0) for x in pairs]; color, marker..., markerstrokecolor = color, label)
        end
        ylims, yticks = log_axis([max(d(a, b), floor_d) for (_, _, d) in differences for (a, b) in pairs]; low = 3, high = 3)
        p2 = plot(; title = "difference between with and without", xlabel = "β", yscale = :log10, ylims, yticks)
        for (label, color, d) in differences, ok in (true, false)
            pp = filter(x -> (x[1].converged == 1 && x[2].converged == 1) == ok, pairs)
            scatter!(p2, [X.f(a.beta) for (a, _) in pp], [max(d(a, b), floor_d) for (a, b) in pp]; color = ok ? color : :white, markersize = 3, markerstrokecolor = color, markerstrokewidth = ok ? 0 : 1, label = ok ? label : "")
        end
        med(k, β) = median_of([x[k].time_s for x in pairs if x[k].beta == β])
        ylims, yticks = log_axis([med(k, β) for k in 1:2 for β in βs])
        p3 = plot(; title = "median time of a run (s)", xlabel = "β", yscale = :log10, ylims, yticks)
        foreach(k -> plot!(p3, broken_line(X, βs, med.(k, βs))...; color = TERM_NAMES[k][3], marker = :circle, markersize = 3, markercolor = TERM_NAMES[k][3], markerstrokewidth = 0, label = TERM_NAMES[k][2]), 1:2)
        foreach(p -> mark_break!(p, X), (p1, p2, p3))
        push!(panels, p1, p2, p3)
        slower = [b.time_s / a.time_s for (a, b) in pairs]
        println("extra term, $model $set: $(length(pairs)) pairs, largest |Δf| $(@sprintf("%.1e", maximum(abs(a.f - b.f) for (a, b) in pairs))), ",
                "largest |Δ order parameter| $(@sprintf("%.1e", maximum(abs(abs(a.m) - abs(b.m)) for (a, b) in pairs))), median time with / without $(@sprintf("%.2f", median_of(slower)))")
    end
    isempty(panels) && return @warn "$check: no pairs with and without the extra term for $model"
    compile(v) = maximum((r.compile_s for r in rows if r.version == v && isfinite(r.compile_s)); init = 0.0)
    entries = [[("$label (compilation $(minutes_or_hours(compile(v))))", (; color, linewidth = 4)) for (v, label, color) in TERM_NAMES]; [(label, (; color, marker = true)) for (label, color, _) in differences];
               ref_line === nothing ? [] : [(ref_line.label, (; color = :black, linewidth = 1))]]
    fig = legend_figure(panels, entries, length(panels) ÷ 3, 3; title = "the extra term of the gradient, $model", size = (1440, 380 * (length(panels) ÷ 3) + 60))
    @info "wrote $(save_figure(fig, joinpath(check_dir(check, model), "diff_env.png")))"
end

# The extra term against χenv, for a model with at least three χenv at the same χpeps (ising_tri): the differences of f and of the order parameter between the runs with and without the term, one line per β
# (median over the seeds, and every seed as a point), the order parameter of both, and the time per cost-function call. f is that of the final state at the same large χenv for all runs (results_f_large.csv).
function plot_diff_env_chienv(check, model)
    m, rows, large = model_settings(model), version_rows(check, model), version_rows(check, model, "results_f_large.csv")
    (without, with) = first.(TERM_NAMES)
    f_large = Dict((r.version, r.set, r.beta, r.seed) => r.f_large for r in large)
    runs = Dict((r.version, r.set, r.beta, r.seed) => r for r in rows if r.version in (without, with) && isfinite(r.f))
    pairs = [(; set, β, seed, a = runs[(without, set, β, seed)], b = r) for ((v, set, β, seed), r) in runs if v == with && haskey(runs, (without, set, β, seed))]
    ref = model_reference(m)
    for χpeps in sort(unique(x.set[2] for x in pairs))
        here = filter(x -> x.set[2] == χpeps, pairs)
        χs, βs = sort(unique(x.set[1] for x in here)), sort(unique(x.β for x in here))
        length(χs) >= 3 || continue
        color(β) = cgrad(:viridis)[length(βs) == 1 ? 0.5 : 0.9 * (findfirst(==(β), βs) - 1) / (length(βs) - 1)]
        common = (; xlabel = "χenv", xticks = (χs, string.(χs)))
        # a panel with y(x) of the pairs on a log axis
        function against_chienv(title, y)
            floor_y = 1.0e-9
            points = [(; x.set, x.β, y = max(y(x), floor_y)) for x in here if isfinite(y(x))]
            isempty(points) && return plot(; title, common...)
            ylims, yticks = log_axis([q.y for q in points]; low = 3, high = 3)
            p = plot(; title, yscale = :log10, ylims, yticks, common...)
            for β in βs
                of(χ) = [q.y for q in points if q.set[1] == χ && q.β == β]
                c = filter(χ -> !isempty(of(χ)), χs)
                plot!(p, c, [median_of(of(χ)) for χ in c]; color = color(β), linewidth = 1.5, label = "")
                scatter!(p, [χ for χ in c for _ in of(χ)], reduce(vcat, of.(c); init = Float64[]); color = color(β), markersize = 3, markerstrokewidth = 0, label = "")
            end
            return p
        end
        Δf(x) = (k = (x.set, x.β, x.seed); abs(get(f_large, (without, k...), NaN) - get(f_large, (with, k...), NaN)))
        p_f = against_chienv("difference of f without and with the term", Δf)
        p_m = against_chienv("difference of $(order_label(m)) without and with the term", x -> abs(abs(x.a.m) - abs(x.b.m)))
        # open circle: with the term; dot: without
        p_o = plot(; title = "$(order_label(m)) (open: with the term)" * (ref === nothing ? "" : ", dashed: $(ref.label)"), common...)
        for β in βs, (k, marker) in ((:b, (; markersize = 5, markercolor = :white, markerstrokewidth = 1.5)), (:a, (; markersize = 2.5, markerstrokewidth = 0)))
            c = filter(x -> x.β == β, here)
            scatter!(p_o, [x.set[1] for x in c], [min(abs(getproperty(x, k).m), 1.0) for x in c]; color = color(β), marker..., markerstrokecolor = color(β), label = "")
        end
        for β in βs
            v = ref === nothing ? nothing : ref.value(β)
            v === nothing || hline!(p_o, [v]; color = color(β), linestyle = :dash, label = "")
        end
        percall(v, χ) = [r.time_s / r.calls for ((w, set, _, _), r) in runs if w == v && set == (χ, χpeps) && r.calls > 1]
        ylims, yticks = log_axis([median_of(percall(v, χ)) for v in (without, with) for χ in χs if !isempty(percall(v, χ))])
        p_t = plot(; title = "time per call (s), median", yscale = :log10, ylims, yticks, common...)
        for (v, _, col) in TERM_NAMES
            c = filter(χ -> !isempty(percall(v, χ)), χs)
            plot!(p_t, c, [median_of(percall(v, χ)) for χ in c]; color = col, marker = :circle, markersize = 3, markercolor = col, markerstrokewidth = 0, label = "")
        end
        entries = [[("β = $β", (; color = color(β), linewidth = 4)) for β in βs]; [(label, (; color = col, linewidth = 4)) for (_, label, col) in TERM_NAMES]]
        fig = legend_figure([p_f, p_m, p_o, p_t], entries, 2, 2; title = "the extra term of the gradient against χenv, $model, χpeps = $χpeps", size = (1100, 840))
        @info "wrote $(save_figure(fig, joinpath(check_dir(check, model), "diff_env_chienv_chipeps$χpeps.png")))"
    end
end

# ----------------------------------------------------------------------------------------------------------------------
selected(check) = isempty(CHECKS) || check in CHECKS
# a check whose figure fails does not stop the others
function try_plot(f, name)
    try
        f()
    catch err
        @error "$name: the plot failed (we continue with the next one)" exception = (err, catch_backtrace())
    end
    return nothing
end
models_of(check) = filter(m -> haskey(MODELS, m), models_with_results(check_task(check)))

for (check, f) in (("check_ctmrg_init", plot_init), ("check_ctmrg_eigensolvers", plot_eigensolvers), ("check_ctmrg_west_updates", plot_west_updates)), model in models_of(check)
    selected(check) && try_plot(() -> f(check_rows(check, model), check_dir(check, model)), "$check, $model")
end
for (check, f) in (("check_vbpeps_versions", (c, model) -> plot_vbpeps_variants(c, model, VERSION_NAMES, "versions", "versions of the vbPEPS"; timing = true)),
                   ("check_vbpeps_starts", (c, model) -> plot_vbpeps_variants(c, model, START_NAMES, "starts", "starts of the vbPEPS")), ("check_vbpeps_diff_env", plot_vbpeps_diff_env)), model in models_of(check)
    selected(check) && try_plot(() -> f(check, model), "$check, $model")
end
for model in models_of("check_vbpeps_diff_env")
    selected("check_vbpeps_diff_env") && try_plot(() -> plot_diff_env_chienv("check_vbpeps_diff_env", model), "check_vbpeps_diff_env against chienv, $model")
end
for model in models_of("check_ctmrg_real_complex")
    selected("check_ctmrg_real_complex") && try_plot(() -> plot_real_complex("check_ctmrg_real_complex", model), "check_ctmrg_real_complex, $model")
end
for model in models_of("check_ctmrg_octant_versions")
    selected("check_ctmrg_octant_versions") && try_plot(() -> plot_octant_versions("check_ctmrg_octant_versions", model), "check_ctmrg_octant_versions, $model")
end
selected("check_ctmrg_exponent") && try_plot(plot_exponent, "check_ctmrg_exponent")
