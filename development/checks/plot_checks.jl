# The figures of the checks, written next to the data of each check: the init, eigensolvers, west_updates and exponent checks, and the versions, the extra term and the starts
# of the vbPEPS (check_vbpeps_versions). The check of the imaginary time evolution has its own plot script (plot_imaginary_time_evolution.jl). The checks themselves run on Hortense or the laptop; copy their data to the laptop first.

using ClusterExpansions, Plots, Printf
using Plots.PlotMeasures
include(joinpath(@__DIR__, "..", "tools", "save_figure.jl"))
include(joinpath(@__DIR__, "..", "tools", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "reference", "references.jl"))

# Only these checks (names separated by +), for example check_ctmrg3d_exponent; empty: all
const CHECKS = split(get(ENV, "CE_CHECKS", ""), '+'; keepempty = false)
# Settings: the data per check, in data/checks/<check>/tfim_g0/ (the starts and the eigensolvers: of every model):
#   "all"  = every CSV file of the check together (a run that was repeated counts once, with the row of the newest file; see RUN_KEYS)
#   ""     = only the newest file; "<name>" = that file (without .csv); nothing = skip this check
# The figures are written next to the newest file that was used.
const RUNS = Dict(
    "check_ctmrg3d_init"          => "",
    "check_ctmrg3d_eigensolvers"  => "all",
    "check_ctmrg3d_west_updates"  => "",
)
# The columns that identify one run of a check (for "all": the same values = the same run, the newest file wins)
const RUN_KEYS = Dict(
    "check_ctmrg3d_init"          => ["chi_env", "chi_peps", "D_CE", "beta", "projectors", "init", "seed"],
    "check_ctmrg3d_eigensolvers"  => ["part", "chi_env", "chi_peps", "D", "beta", "solver", "warm"],
    "check_ctmrg3d_west_updates"  => ["chi_env", "chi_peps", "D_CE", "beta", "projectors", "west_updates", "case"],
)
# the projectors of the init and west_updates checks: each gets its own figure, <name>.pdf for :svd and <name>_obliqueclass.pdf for :oblique with class projectors
const CHECK_PROJECTORS = ["svd", "obliqueclass", "oblique"]
projector_tag(tag, proj) = proj == "svd" ? tag : "$(tag)_$proj"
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

# The rows of a check (see RUNS) and the newest file used (its name gives the names of the figures); nothing if there is no data
function data_of(check; model = "tfim_g0")
    run = RUNS[check]
    run === nothing && return nothing
    dir = model_data_dir("checks/$check", model)
    isdir(dir) || (@warn "$check: no folder $dir (copy it from Hortense first)"; return nothing)
    files = filter(f -> endswith(f, ".csv"), readdir(dir; join = true))
    if run == "" || run == "all"
        isempty(files) && (@warn "$check: no data in $dir"; return nothing)
        files = sort(files; by = mtime)
        run == "" && (files = files[end:end])
    else
        path = joinpath(dir, endswith(run, ".csv") ? run : run * ".csv")
        isfile(path) || (@warn "$check: no file $path"; return nothing)
        files = [path]
    end
    header = readline(files[end])
    files = filter(f -> readline(f) == header, files)
    keycols = RUN_KEYS[check]
    byrun = Dict{Any, Dict}()          # the same run in a later file replaces the earlier row
    order = []
    for f in files, r in read_rows(f)
        k = Tuple(get(r, c, "") for c in keycols)
        haskey(byrun, k) || push!(order, k)
        byrun[k] = r
    end
    length(files) > 1 && @info "$check: $(length(order)) runs from $(length(files)) files ($(join(basename.(files), ", ")))"
    return [byrun[k] for k in order], files[end]
end
setname(r) = "($(r["chi_env"]),$(r["chi_peps"]),$(r["D_CE"]))"
pngpath(csv, tag) = replace(csv, r"\.csv$" => "_$tag.png")

# check_ctmrg3d_init: one figure per kind of projectors with all sets and β together. The number of iterations depends on the set and on β, so we divide it by that of the reference start (BP) at the same set and β.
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

function plot_init(rows, csv)
    for proj in INIT_PROJECTORS
        any(r -> r["projectors"] == proj, rows) || continue
        @info "wrote $(save_figure(init_figure(rows, proj), pngpath(csv, projector_tag("init", proj))))"
    end
    init_table(rows)
end

# The table of check_ctmrg3d_init: per (set, β, projectors) the iterations of the BP start, the warm start and :ones, and the mean (min-max) of the seeds of the other starts
function init_table(rows)
    stat(v) = isempty(v) ? "-" : length(v) == 1 ? @sprintf("%.0f", v[1]) : @sprintf("%.1f (%.0f-%.0f)", sum(v) / length(v), minimum(v), maximum(v))
    println("\n===== check_ctmrg3d_init: CTMRG3D iterations per start; * = not all converged, + = another |m| than BP =====")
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

# check_ctmrg3d_eigensolvers (the solvers of ρ_F in CTMRG3DOctant). Two figures per model:
#   eigensolvers_runs   part 2 (whole runs): per (set, β) the time per iteration, the products ρ_F·v per iteration and |m| − m(reference solver) of every solver
#   eigensolvers_step   part 1 (one step on the same environment): time and number of products per F against F, warm (filled) and cold (open) start
const EIGEN_SOLVERS = [("subspace", :royalblue, :circle), ("block_lanczos", :seagreen, :diamond), ("dense_block_lanczos", :darkorange, :utriangle), ("dense_eigen", :crimson, :square),
                       ("arnoldi", :seagreen, :diamond), ("dense_arnoldi", :darkorange, :utriangle)]   # the last two: complex O
const EIGEN_REFERENCE = "dense_eigen"      # the solver whose m is the reference of the third panel (the first solver of the file if it has no rows)
eigen_set(r) = "($(r["chi_env"]),$(r["chi_peps"]),$(r["D"]))"
efloat(r, k) = isempty(r[k]) ? NaN : parse(Float64, r[k])

function plot_eigensolvers(rows, csv)
    rows2 = [r for r in rows if r["part"] == "2"]
    rows1 = [r for r in rows if r["part"] == "1"]
    isempty(rows2) || eigen_runs_figure(rows2, csv)
    isempty(rows1) || eigen_step_figure(rows1, csv)
end

function eigen_runs_figure(rows, csv)
    cats = sort(unique((eigen_set(r), efloat(r, "beta")) for r in rows); by = c -> (c[1], c[2]))
    xpos = Dict(c => i for (i, c) in enumerate(cats))
    ticks = (1:length(cats), ["$(c[1]) β=$(c[2])" for c in cats])
        common = (; xticks = ticks, xrotation = 40, xlims = (0.5, length(cats) + 0.5), titlefontsize = 10)
    # log axis with ticks at 1, 2, ..., 9 × 10^k written as plain numbers, limits just around the data
    plainticks(lo, hi) = (t = [m * 10.0^e for e in floor(Int, log10(lo)):ceil(Int, log10(hi)) for m in 1:9 if lo <= m * 10.0^e <= hi];
                          (t, [x >= 1 ? string(round(Int, x)) : string(round(x; sigdigits = 2)) for x in t]))
    tvals = [efloat(r, "time_s") / efloat(r, "iterations") for r in rows]
    nvals = [efloat(r, "products") / efloat(r, "iterations") for r in rows]
    # top of the range: rounded up to the next tick (1, 2, ..., 9 × 10^k)
    snapup(x) = (e = floor(Int, log10(x)); ceil(x / 10.0^e) * 10.0^e)
    yl(v) = (minimum(filter(isfinite, v)) / 1.25, snapup(maximum(filter(isfinite, v)) * 1.1))
    pt = plot(; title = "time per iteration (s)", ylabel = "s / iteration", yscale = :log10, ylims = yl(tvals), yticks = plainticks(yl(tvals)...),
              legend = :right, common...)
    pn = plot(; title = "products ρ_F·v per iteration", ylabel = "products / iteration", yscale = :log10, ylims = yl(nvals), yticks = plainticks(yl(nvals)...),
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
    isempty(dmall) || plot!(pm; ylims = (minimum(dmall) / 3, maximum(dmall) * 3))
    fig = plot(pt, pn, pm; layout = (1, 3), size = (2100, 650), left_margin = 16mm, bottom_margin = 22mm,
               plot_title = "CTMRG3DOctant, eigensolvers of ρ_F, whole runs from the same cold start (reference of |Δm|: $ref)")
    @info "wrote $(save_figure(fig, joinpath(dirname(csv), "eigensolvers_runs.png")))"
end

# One β: the one with the most values of F
function eigen_step_figure(rows, csv)
    n_F(β) = length(unique(r["F"] for r in rows if efloat(r, "beta") == β))
    β = argmax(β -> (n_F(β), β), unique(efloat.(rows, "beta")))
    rows = [r for r in rows if efloat(r, "beta") == β]
    solvers = [sv for sv in EIGEN_SOLVERS if any(r -> r["solver"] == sv[1], rows)]
    # the ticks are the values of F, with their set
    sets = sort(unique((efloat(r, "F"), "$(r["F"])\n($(r["chi_env"]),$(r["chi_peps"]))") for r in rows))
    common = (; xlabel = "F = χenv χpeps² D (χenv, χpeps)", xscale = :log10, yscale = :log10, xticks = (first.(sets), last.(sets)), xlims = (sets[1][1] / 1.15, sets[end][1] * 1.15), titlefontsize = 10)
    pt = plot(; title = "time of one P_c (s), fastest of the repetitions", ylabel = "time (s)", legend = :topleft, legendfontsize = 7, common...)
    pn = plot(; title = "products ρ_F·v per F", ylabel = "products / F", legend = false, common...)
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
    @info "wrote $(save_figure(fig, joinpath(dirname(csv), "eigensolvers_step.png")))"
end

# check_ctmrg3d_exponent, the scan of the exponent P of the :svd projectors U·S^P. Per model the order parameter against β for every P, with BP and a reference, and its error.
# The last figure compares the models, for :svd and :oblique. Left: the P at which the order parameter equals the reference, per β, with the single best P of every scan (the smallest rms error
# over all its β, also those below βc). Right: the error with that single P, with the common best P of all models for these projectors, and with P = 1/2.
# projectors = "svd" or "oblique"; for a P that also has results with class projectors we take only those
function read_exponent(model, projectors = "svd")
    dir = model_data_dir("checks/check_ctmrg3d_exponent", model)
    plain, class = (isfile(joinpath(dir, f)) ? exponent_rows(joinpath(dir, f), c) : [] for (f, c) in ((projectors == "svd" ? "results.csv" : "results_$projectors.csv", false), ("results_$(projectors)_class.csv", true)))
    key(r) = (r.pepo, r.D_CE, r.P)
    return vcat(filter(r -> r.P == "BP" || !(key(r) in key.(class)), plain), class)
end
function exponent_rows(path, class)
    rows = read_rows(path)
    return [(; class, run = r["run"], pepo = r["pepo"], D_CE = parse(Int, r["D_CE"]), chi_env = parse(Int, r["chi_env"]), chi_peps = parse(Int, r["chi_peps"]), beta = num(r, "beta"), P = r["P"],
             obs1 = efloat(r, "obs1"), obs2 = efloat(r, "obs2"), eps_last = efloat(r, "eps_last")) for r in rows]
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
    @info "wrote $(save_figure(fig, joinpath(model_data_dir("checks/check_ctmrg3d_exponent", model), "exponent_$(projectors == "svd" ? "" : projectors * "_")D$(D)_$pepo.png")))"
    table = map(βs) do β
        pts = sort(points[β])
        (; β, t = β / m.beta_c, pts, ref = ref(β), bp = get(bp, β, NaN), P = β > m.beta_c && isfinite(ref(β)) ? best_P(first.(pts), last.(pts), ref(β)) : nothing)
    end
    return (; name = model, model = "$model, D_CE $D, $projectors", projectors, exact = m.exact, table)
end

function plot_exponent()
    models = models_with_results("checks/check_ctmrg3d_exponent")
    isempty(models) && return @warn "check_ctmrg3d_exponent: no data (copy it from Hortense first)"
    out = joinpath(DATA_DIR, "checks", "check_ctmrg3d_exponent")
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
    @info "wrote $(save_figure(fig, joinpath(out, "exponent_best_P.png")))"
    # the numbers; the P of g = 0 with the same projectors is a prediction for the other models
    open(joinpath(out, "exponent_best_P.csv"), "w") do io
        println(io, "model,projectors,n_beta,P,rms_P,common_P,rms_common_P,P_of_g0,rms_P_of_g0,rms_P0.5")
        for (i, s) in enumerate(scans)
            k = findfirst(r -> r.exact && r.projectors == s.projectors, scans)
            P0 = k === nothing ? NaN : single[k]
            rms(P) = isnan(P) ? NaN : round(rms_error(s, P)[1]; sigdigits = 4)
            println(io, join((replace(s.model, ", " => " "), s.projectors, rms_error(s, single[i])[2], single[i], rms(single[i]), common[s.projectors], rms(common[s.projectors]), P0, rms(P0), rms(0.5)), ","))
            println("$(s.model): rms error over $(rms_error(s, single[i])[2]) β with its best P = $(single[i]) $(rms(single[i])), common P = $(common[s.projectors]) $(rms(common[s.projectors])), ",
                    "P of g = 0 = $P0 $(rms(P0)), P = 1/2 $(rms(0.5))")
        end
    end
end

# check_ctmrg3d_west_updates: one row of three panels per (set, projectors): |m|, the CTMRG3D time and the number of West updates (partial_ctmrgstep calls)
# against β, one line per west_updates; one figure per kind of projectors (xcross = not converged: stopped by the iteration cap, the stagnation stop or the time limit)
function plot_west_updates(rows, csv)
    haskey(rows[1], "case") && return plot_west_updates_old(rows, csv)
    for proj in CHECK_PROJECTORS
        any(r -> r["projectors"] == proj, rows) && west_updates_figure(rows, csv, proj)
    end
end
function west_updates_figure(rows, csv, proj)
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
    @info "wrote $(save_figure(fig, pngpath(csv, projector_tag("west_updates", proj))))"
end

# The CSV of the old version of the check (column case, own PEPOs with D = 4 and 5)
function plot_west_updates_old(rows, csv)
    p1 = plot(; title = "|m|", xlabel = "β", legend = :topleft); p2 = plot(; title = "CTMRG time (s)", xlabel = "β", legend = false)
    p3 = plot(; title = "partial_ctmrgstep calls", xlabel = "β", legend = false)
    for c in unique(getindex.(rows, "case"))
        rr = sort([r for r in rows if r["case"] == c]; by = r -> num(r, "beta"))
        plot!(p1, num.(rr, "beta"), abs.(num.(rr, "m")); marker = :circle, label = c)
        plot!(p2, num.(rr, "beta"), num.(rr, "t_ctm_s"); marker = :circle)
        plot!(p3, num.(rr, "beta"), num.(rr, "partial_steps"); marker = :circle)
    end
    fig = plot(p1, p2, p3; layout = (1, 3), size = (1500, 420), left_margin = 6mm, bottom_margin = 6mm)
    @info "wrote $(save_figure(fig, pngpath(csv, "plots")))"
end

# check_vbpeps_versions: per model and (χenv, χpeps) a figure of the versions (versions_*), of the starts (starts_*) and of the extra term of the gradient (term_*).
# A run is correct if its f is within VERSION_TOL of the reference: the lowest f that at least two runs reach and that new environments confirm.
# versions and starts: the order parameter of every run, the fraction of correct runs, the core hours per correct run (all runs of a variant, divided by the number of correct ones) and
# |f - reference| during the optimization at VERSION_TRACE_BETA; the versions also the time per cost-function call and the time of the compilation.
const VERSION_NAMES = [("sander", "Sander (PEPSKit)", :gray40), ("lander", "Lander (BetterPEPSKit)", :darkorange), ("lander_bp", "Lander, BP start", :royalblue), ("ours", "ours", :darkgreen)]
const START_NAMES = [("ours", "BP", :darkgreen), ("start_nishino", "Nishino-Okunishi", :royalblue), ("start_ones", "ones", :purple), ("start_k0", "random", :darkorange),
                     ("start_k1", "random, 1 step", :firebrick), ("start_k20", "random, 20 steps", :gray40)]
const TERM_NAMES = [("ours", "without the extra term", :darkgreen), ("ours_term", "with the extra term", :darkorange)]
const VERSION_TOL = 1.0e-5
const VERSION_TRACE_BETA = Dict("tfim_g0" => 0.2225, "bh_b" => 0.515)

# the rows of a file of this check as named tuples, only those of the newest run of every version, set and β
function version_rows(dir, name)
    path = joinpath(dir, name)
    isfile(path) || return NamedTuple[]
    number(r, k) = something(tryparse(Float64, get(r, k, "")), NaN)
    rows = [(; run = String(r["run"]), version = String(r["version"]), set = (Int(number(r, "chi_env")), Int(number(r, "chi_peps"))), (Symbol(k) => k in ("converged", "timed_out") ? Float64(r[k] == "true") : number(r, k) for k in keys(r) if !(k in ("run", "version", "check")))...)
            for r in read_rows(path)]
    key(r) = (r.version, r.set, get(r, :beta, NaN))
    newest = Dict{Any, String}()
    foreach(r -> newest[key(r)] = max(get(newest, key(r), ""), r.run), rows)
    return filter(r -> r.run == newest[key(r)], rows)
end

# the lowest verified f that at least two runs share (classical Ising model: only within the bounds of check_f); NaN if there is none
function version_reference(m, rows)
    possible(r) = !(m.kind === :ising && m.g == 0) || isempty(check_f(r.beta, r.f))
    fs = sort([r.f for r in rows if isfinite(r.f) && abs(r.f_fresh - r.f) <= VERSION_TOL && possible(r)])
    i = findfirst(i -> fs[i + 1] - fs[i] <= VERSION_TOL, 1:(length(fs) - 1))
    return i === nothing ? NaN : fs[i]
end

function plot_vbpeps_versions(model)
    plot_vbpeps_variants(model, VERSION_NAMES, "versions", "versions of the vbPEPS"; timing = true)
    plot_vbpeps_variants(model, START_NAMES, "starts", "starts of the vbPEPS")
    plot_vbpeps_term(model)
end

minutes_or_hours(s) = s < 60 ? @sprintf("%.0f s", s) : s < 3600 ? @sprintf("%.0f min", s / 60) : @sprintf("%.1f h", s / 3600)

# names: (variant, label, colour); tag: of the file; timing: also the panels of the time per call and of the compilation
function plot_vbpeps_variants(model, names, tag, title; timing = false)
    m, trace_β = model_settings(model), VERSION_TRACE_BETA[model]
    dir = model_data_dir("checks/check_vbpeps_versions", model)
    rows, warmup, traces = (version_rows(dir, f) for f in ("results.csv", "results_warmup.csv", "results_traces.csv"))
    # only the sets with at least two of these variants
    number(s) = count(v -> any(r -> r.version == v[1] && r.set == s, rows), names)
    sets = sort(filter(s -> number(s) >= 2, unique(r.set for r in rows)); by = s -> s[1] * s[2]^2)
    isempty(sets) && return @warn "check_vbpeps_versions: no $tag to compare for $model"
    versions = [v for v in names if any(r -> r.version == v[1] && r.set in sets, rows)]
    ref_line = model_reference(m)
    xticks, xlims = (eachindex(versions), [replace(v[2], " (" => "\n(", ", " => "\n", "-O" => "-\nO") for v in versions]), (0.5, length(versions) + 0.5)
    hours(rr) = sum(r.time_s * r.cores for r in rr; init = 0.0) / 3600
    for set in sets
        here = filter(r -> r.set == set, rows)
        βs = sort(unique(r.beta for r in here))
        ref = Dict(β => version_reference(m, filter(r -> r.beta == β, here)) for β in βs)
        correct(r) = abs(r.f - ref[r.beta]) <= VERSION_TOL
        judged = filter(r -> isfinite(ref[r.beta]), here)
        # a lower f than every run of ours: then our runs are not the best ones, or the reference itself is wrong
        for β in βs
            best = minimum((r.f for r in here if r.beta == β && r.version == "ours" && isfinite(r.f)); init = Inf)
            isfinite(best) && ref[β] < best - VERSION_TOL && @warn "check_vbpeps_versions $set β = $β: the reference $(ref[β]) is below the lowest f of ours, $best"
        end
        missing_ref = [β for β in βs if isnan(ref[β])]
        isempty(missing_ref) || @warn "check_vbpeps_versions $set: no reference at β = $(join(missing_ref, ", ")), so these β do not count"

        p_m = plot(; title = "every run", xlabel = "β", ylabel = order_label(m), legend = :topleft, legendfontsize = 7, ylims = (-0.03, 1.03))
        ref_line === nothing || plot!(p_m, reference_line(m, ref_line, minimum(βs), maximum(βs))...; color = :black, label = ref_line.label)
        p_c = plot(; title = "correct runs", xlabel = "β", ylabel = "fraction", legend = false, ylims = (-0.05, 1.05))
        p_h = plot(; title = "cost", ylabel = "core hours per correct run", yscale = :log10, legend = false, xticks, xlims)
        p_f = plot(; title = "β = $trace_β", xlabel = "time (s)", ylabel = "|f − reference|", xscale = :log10, yscale = :log10, legend = false)
        p_t = plot(; title = "time per call", ylabel = "s", yscale = :log10, xticks, xlims, legend = :topright, legendfontsize = 7)
        p_w = plot(; title = "compilation", ylabel = "s", yscale = :log10, xticks, xlims, legend = false)
        println("\n===== check_vbpeps_versions: $tag, $model $set =====")
        println(rpad("variant", 26), rpad("correct", 12), rpad("spread of |m|", 16), rpad("core h", 10), rpad("per correct run", 18), "compilation")
        costs = Float64[]
        for (k, (v, label, color)) in enumerate(versions)
            mine = filter(r -> r.version == v, here)
            # the versions next to each other at every β
            shift = (k - (length(versions) + 1) / 2) * 0.012 * (maximum(βs) - minimum(βs))
            shown = filter(r -> isfinite(r.m), mine)
            for (ok, markershape) in ((true, :circle), (false, :xcross))
                rr = filter(r -> correct(r) == ok, shown)
                scatter!(p_m, [r.beta + shift for r in rr], [min(abs(r.m), 1.0) for r in rr]; color, markershape, markersize = 4, markerstrokewidth = 0.5, label = ok ? label : "")
            end
            jv = filter(r -> r.version == v, judged)
            isempty(jv) && continue
            jβ = sort(unique(r.beta for r in jv))
            frac(β) = (rr = filter(r -> r.beta == β, jv); count(correct, rr) / length(rr))
            plot!(p_c, jβ, frac.(jβ); color, marker = :circle, markersize = 4)
            n = count(correct, jv)
            n > 0 && push!(costs, hours(jv) / n)
            n > 0 && bar!(p_h, [k], [hours(jv) / n]; color, bar_width = 0.6, fillto = 1.0e-4)
            n > 0 || annotate!(p_h, k, 0.5 * maximum(costs; init = 1.0e-2), text("none\ncorrect", 7))
            for s in unique(r.seed for r in traces if r.version == v && r.set == set && r.beta == trace_β)
                tr = filter(r -> r.version == v && r.set == set && r.beta == trace_β && r.seed == s && r.time_s > 0 && isfinite(r.f), traces)
                isfinite(get(ref, trace_β, NaN)) && plot!(p_f, [r.time_s for r in tr], [max(abs(r.f - ref[trace_β]), 1.0e-9) for r in tr]; color, alpha = 0.7)
            end
            w = [r.first_s - r.second_s for r in warmup if r.version == v]
            if !isempty(w)
                bar!(p_w, [k], [maximum(w)]; color, bar_width = 0.6, fillto = 1.0)
                annotate!(p_w, k, 1.3 * maximum(w), text(minutes_or_hours(maximum(w)), 8, :bottom))
            end
            spread = [maximum(ms) - minimum(ms) for β in jβ for ms in ([abs(r.m) for r in jv if r.beta == β && isfinite(r.m)],) if length(ms) > 1]
            println(rpad(label, 26), rpad("$n of $(length(jv))", 12), rpad(isempty(spread) ? "-" : @sprintf("%.1e", maximum(spread)), 16), rpad(@sprintf("%.2f", hours(jv)), 10),
                    rpad(n == 0 ? "-" : @sprintf("%.3f", hours(jv) / n), 18), isempty(w) ? "-" : minutes_or_hours(maximum(w)))
        end
        isempty(costs) || plot!(p_h; ylims = (minimum(costs) / 5, 2 * maximum(costs)))
        hline!(p_f, [VERSION_TOL]; color = :black, linestyle = :dot)
        isempty(warmup) || plot!(p_w; ylims = (1.0, 4 * maximum(max(r.first_s - r.second_s, 2.0) for r in warmup)))
        scatter!(p_m, [NaN], [NaN]; color = :black, markershape = :xcross, markersize = 4, label = "wrong f")
        # the time per call of all sets: a marker per set
        for (a, s) in enumerate(sets)
            percall(v) = [r.time_s / r.calls for r in rows if r.set == s && r.version == v && r.calls > 1]
            ks = [k for k in eachindex(versions) if !isempty(percall(versions[k][1]))]
            plot!(p_t, ks, [sort(percall(versions[k][1]))[(end + 1) ÷ 2] for k in ks]; color = :gray60, marker = [:circle, :diamond, :rect, :utriangle][mod1(a, 4)], markersize = 6,
                  markercolor = [versions[k][3] for k in ks], label = "$s")
        end
        panels = timing ? [p_m, p_c, p_h, p_f, p_t, p_w] : [p_m, p_c, p_h, p_f]
        fig = plot(panels...; layout = (2, length(panels) ÷ 2), size = (500 * (length(panels) ÷ 2), 850), left_margin = 7mm, bottom_margin = 8mm, plot_title = "$title, $model, (χenv, χpeps) = $set")
        @info "wrote $(save_figure(fig, joinpath(dir, "$(tag)_$(set[1])_$(set[2]).png")))"
    end
end

# The extra term of the gradient, one row per (χenv, χpeps): the order parameter with and without it, the differences of f and of the order parameter between the two runs with the same seed,
# and the median time of a run. Crosses: one of the two runs did not converge.
function plot_vbpeps_term(model)
    m, dir = model_settings(model), model_data_dir("checks/check_vbpeps_versions", model)
    rows, warmup = (version_rows(dir, f) for f in ("results.csv", "results_warmup.csv"))
    (without, with) = first.(TERM_NAMES)
    sets = sort(unique(r.set for r in rows if r.version == with); by = s -> s[1] * s[2]^2)
    isempty(sets) && return @warn "check_vbpeps_versions: no runs with the extra term for $model"
    ref_line, floor_d, panels = model_reference(m), 1.0e-16, []
    for set in sets
        runs = Dict((r.version, r.beta, r.seed) => r for r in rows if r.set == set && r.version in (without, with) && isfinite(r.f))
        pairs = [(runs[(without, β, seed)], r) for ((v, β, seed), r) in runs if v == with && haskey(runs, (without, β, seed))]
        isempty(pairs) && continue
        βs = sort(unique(r.beta for (r, _) in pairs))
        p1 = plot(; title = "$set", xlabel = "β", ylabel = order_label(m), legend = :topleft)
        ref_line === nothing || plot!(p1, reference_line(m, ref_line, minimum(βs), maximum(βs))...; color = :black, label = ref_line.label)
        p2 = plot(; title = "difference with and without", xlabel = "β", yscale = :log10, legend = :topright, legendfontsize = 7)
        p3 = plot(; title = "time of a run", xlabel = "β", ylabel = "s", yscale = :log10, legend = :topleft, legendfontsize = 7)
        for (k, (v, label, color)) in enumerate(TERM_NAMES)
            mine = getindex.(pairs, k)
            scatter!(p1, [r.beta for r in mine], [min(abs(r.m), 1.0) for r in mine]; color, markershape = k == 1 ? :circle : :xcross, markersize = k == 1 ? 6 : 4, label)
            w = [r.first_s - r.second_s for r in warmup if r.version == v && r.set == set]
            med(β) = (t = sort([r.time_s for r in mine if r.beta == β]); t[(end + 1) ÷ 2])
            plot!(p3, βs, med.(βs); color, marker = :circle, label = label * (isempty(w) ? "" : ", compilation $(minutes_or_hours(maximum(w)))"))
        end
        for (label, color, d) in (("|Δf|", :black, (a, b) -> abs(a.f - b.f)), ("|Δ order parameter|", :firebrick, (a, b) -> abs(abs(a.m) - abs(b.m)))), (ok, markershape) in ((true, :circle), (false, :xcross))
            pp = filter(p -> (p[1].converged == 1 && p[2].converged == 1) == ok, pairs)
            scatter!(p2, [a.beta for (a, _) in pp], [max(d(a, b), floor_d) for (a, b) in pp]; color, markershape, markersize = 4, markerstrokewidth = 0.3, label = ok ? label : "")
        end
        push!(panels, p1, p2, p3)
        slower = sort([b.time_s / a.time_s for (a, b) in pairs])
        println("extra term, $model $set: $(length(pairs)) pairs, largest |Δf| $(@sprintf("%.1e", maximum(abs(a.f - b.f) for (a, b) in pairs))), ",
                "largest |Δ order parameter| $(@sprintf("%.1e", maximum(abs(abs(a.m) - abs(b.m)) for (a, b) in pairs))), median time with / without $(@sprintf("%.2f", slower[(end + 1) ÷ 2]))")
    end
    isempty(panels) && return @warn "check_vbpeps_versions: no pairs with and without the extra term for $model"
    fig = plot(panels...; layout = (length(panels) ÷ 3, 3), size = (1500, 420 * (length(panels) ÷ 3)), left_margin = 7mm, bottom_margin = 8mm, plot_title = "the extra term of the gradient, $model")
    @info "wrote $(save_figure(fig, joinpath(dir, "term.png")))"
end

selected(check) = isempty(CHECKS) || check in CHECKS
# the models with data of a check
check_models(check) = (dir = joinpath(DATA_DIR, "checks", check); isdir(dir) ? filter(m -> haskey(MODELS, m), readdir(dir)) : String[])
for (check, f, models) in (("check_ctmrg3d_init", plot_init, check_models("check_ctmrg3d_init")), ("check_ctmrg3d_eigensolvers", plot_eigensolvers, check_models("check_ctmrg3d_eigensolvers")), ("check_ctmrg3d_west_updates", plot_west_updates, ["tfim_g0"])), model in models
    selected(check) || continue
    d = data_of(check; model)
    d === nothing && continue
    try
        f(d...)
    catch err
        @error "$check: the plot failed (we continue with the next check)" exception = (err, catch_backtrace())
    end
end
for (check, f) in (("check_vbpeps_versions", plot_vbpeps_versions),), model in models_with_results("checks/$check")
    selected(check) || continue
    try
        f(model)
    catch err
        @error "$check, $model: the plot failed" exception = (err, catch_backtrace())
    end
end
if selected("check_ctmrg3d_exponent")
    try
        plot_exponent()
    catch err
        @error "check_ctmrg3d_exponent: the plot failed" exception = (err, catch_backtrace())
    end
end
