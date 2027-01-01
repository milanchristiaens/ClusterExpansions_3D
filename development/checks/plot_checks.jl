# The figures of the checks, written next to the data of each check: the init, eigensolvers, west_updates, exponent, diff_env and decompositions checks, the starts of the vbPEPS, and PEPSKit against
# BetterPEPSKit. The check of the imaginary time evolution has its own plot script (plot_imaginary_time_evolution.jl). The checks themselves run on Hortense or the laptop; copy their data to the laptop first.

using ClusterExpansions, Plots, Printf
using Plots.PlotMeasures
include(joinpath(@__DIR__, "..", "tools", "save_figure.jl"))
include(joinpath(@__DIR__, "..", "tools", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "reference", "references.jl"))

# Only these checks (names separated by +), for example check_ctmrg3d_exponent; empty: all
const CHECKS = split(get(ENV, "CE_CHECKS", ""), '+'; keepempty = false)
# Settings: the data per check, in data/checks/<check>/tfim_g0/:
#   "all"  = every CSV file of the check together (a run that was repeated counts once, with the row of the newest file; see RUN_KEYS)
#   ""     = only the newest file (decompositions: the newest run folder); "<name>" = that file (without .csv) or run folder; nothing = skip this check
# The figures are written next to the newest file that was used.
const RUNS = Dict(
    "check_ctmrg3d_init"          => "",
    "check_ctmrg3d_eigensolvers"  => "all",
    "check_vbpeps_diff_env"       => "all",
    "check_ctmrg3d_west_updates"  => "",
    "check_vbpeps_decompositions" => "",
)
# The columns that identify one run of a check (for "all": the same values = the same run, the newest file wins)
const RUN_KEYS = Dict(
    "check_ctmrg3d_init"          => ["chi_env", "chi_peps", "D_CE", "beta", "projectors", "init", "seed"],
    "check_ctmrg3d_eigensolvers"  => ["part", "chi_env", "chi_peps", "D", "beta", "solver", "warm"],
    "check_vbpeps_diff_env"       => ["chi_env", "chi_peps", "D_CE", "beta", "diff_env"],
    "check_ctmrg3d_west_updates"  => ["chi_env", "chi_peps", "D_CE", "beta", "projectors", "west_updates", "case"],
    "check_vbpeps_decompositions" => ["chi_env", "chi_peps", "D_CE", "network", "method"],
)
# the projectors of the init and west_updates checks: each gets its own figure, <name>.pdf for :svd and <name>_obliqueclass.pdf for :oblique with class projectors
const CHECK_PROJECTORS = ["svd", "obliqueclass", "oblique"]
projector_tag(tag, proj) = proj == "svd" ? tag : "$(tag)_$proj"
const EXPONENT_REFERENCE_CASE = "vbpeps_bp"   # the reference of the exponent check: this case of comparing_algorithms on the same PEPO (tfim_g0: the magnetization of Talapov and Blöte)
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
function data_of(check)
    run = RUNS[check]
    run === nothing && return nothing
    dir = model_data_dir("checks/$check", "tfim_g0")
    isdir(dir) || (@warn "$check: no folder $dir (copy it from Hortense first)"; return nothing)
    folders = check == "check_vbpeps_decompositions"     # this check has one run folder per run, with results.csv in it
    files = folders ? [joinpath(d, "results.csv") for d in readdir(dir; join = true) if isfile(joinpath(d, "results.csv"))] :
                      filter(f -> endswith(f, ".csv"), readdir(dir; join = true))
    if run == "" || run == "all"
        isempty(files) && (@warn "$check: no data in $dir"; return nothing)
        files = sort(files; by = mtime)
        run == "" && (files = files[end:end])
    else
        path = folders ? joinpath(dir, run, "results.csv") : joinpath(dir, endswith(run, ".csv") ? run : run * ".csv")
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
const INIT_STARTS = [("bp", "BP"), ("warm", "warm"), ("ones", "ones"), ("random", "random"), ("nishino_okunishi", "N-O")]   # N-O = Nishino-Okunishi
const INIT_FLOOR = 1.0e-8                         # smaller differences of |m| are drawn here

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
    xticks, xlims = (eachindex(starts), last.(starts)), (0.5, length(starts) + 0.5)
    p1 = plot(; title = ":$proj, iterations", ylabel = "iterations / those of the $(reference[2]) start", yscale = :log2, xticks, xlims, legend = false,
              yticks = ([0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32], ["1/8", "1/4", "1/2", "1", "2", "4", "8", "16", "32"]))
    p2 = plot(; title = ":$proj, order parameter", ylabel = "| |m| - |m| of the $(reference[2]) start |", yscale = :log10, xticks, xlims, legend = :outerright, legendfontsize = 7)
    hline!(p1, [1.0]; color = :gray, linestyle = :dot)
    for (k, (init, _)) in enumerate(starts)
        here = [r for r in rows if r["init"] == init]
        for (a, s) in enumerate(sets), (b, β) in enumerate(βs)
            rr = [r for r in here if key(r) == (s, β)]
            # the β next to each other inside the column of a start
            x = k - 0.3 + 0.6 * (b - 0.5) / length(βs)
            color = cgrad(:viridis)[length(βs) == 1 ? 0.5 : 0.95 * (b - 1) / (length(βs) - 1)]
            for (conv, markershape) in ((true, [:circle, :diamond, :rect, :utriangle][mod1(a, 4)]), (false, :xcross))
                c = [r for r in rr if (r["status"] == "converged") == conv]
                isempty(c) || foreach(((p, f),) -> scatter!(p, fill(x, length(c)), f.(c); color, markershape, markersize = 4, markerstrokewidth = 0.5, label = ""), ((p1, ratio), (p2, Δm)))
            end
        end
        isempty(here) || plot!(p1, [k - 0.35, k + 0.35], fill(exp(sum(log.(ratio.(here))) / length(here)), 2); color = :red3, linewidth = 2)
    end
    # the legend: a colour per β, a marker per set, the mean and the cross
    for (b, β) in enumerate(βs)
        scatter!(p2, [NaN], [NaN]; color = cgrad(:viridis)[length(βs) == 1 ? 0.5 : 0.95 * (b - 1) / (length(βs) - 1)], markershape = :circle, markersize = 4, label = "β = $β")
    end
    foreach(((a, s),) -> scatter!(p2, [NaN], [NaN]; color = :white, markershape = [:circle, :diamond, :rect, :utriangle][mod1(a, 4)], markersize = 4, label = s), enumerate(sets))
    scatter!(p2, [NaN], [NaN]; color = :black, markershape = :xcross, markersize = 4, label = "not converged")
    plot!(p2, [NaN], [NaN]; color = :red3, linewidth = 2, label = "geometric mean (left)")
    return panel_figure([p1, p2]; layout = grid(1, 2, widths = [0.45, 0.55]), size = (1300, 480), left_margin = 8mm, bottom_margin = 6mm)
end

function plot_init(rows, csv)
    for proj in CHECK_PROJECTORS
        any(r -> r["projectors"] == proj, rows) || continue
        @info "wrote $(save_figure(init_figure(rows, proj), pngpath(csv, projector_tag("init", proj))))"
    end
    init_table(rows)
end

# The table of check_ctmrg3d_init: per (set, β, projectors) the iterations of the BP start, the warm start and :ones, and the mean (min-max) of the seeds of the other starts
function init_table(rows)
    stat(v) = isempty(v) ? "-" : length(v) == 1 ? @sprintf("%.0f", v[1]) : @sprintf("%.1f (%.0f-%.0f)", sum(v) / length(v), minimum(v), maximum(v))
    println("\n===== check_ctmrg3d_init: CTMRG3D iterations per start; * = not all converged =====")
    println(rpad("set", 12), rpad("β", 7), rpad("projectors", 14), rpad("BP", 18), rpad("warm", 18), rpad("ones", 18), rpad("random: mean (min-max)", 34), "Nishino-Okunishi: mean (min-max)")
    for s in unique(setname.(rows)), β in sort(unique(num.(rows, "beta"))), proj in CHECK_PROJECTORS
        sel = [r for r in rows if setname(r) == s && num(r, "beta") == β && r["projectors"] == proj]
        isempty(sel) && continue
        col(init) = (rr = [r for r in sel if r["init"] == init];
                     isempty(rr) ? "-" : stat(num.(rr, "iterations")) * (all(r -> r["status"] == "converged", rr) ? "" : " *"))
        println(rpad(s, 12), rpad(β, 7), rpad(proj, 14), rpad(col("bp"), 18), rpad(col("warm"), 18), rpad(col("ones"), 18), rpad(col("random"), 34), col("nishino_okunishi"))
    end
end

# check_ctmrg3d_eigensolvers (the solvers of ρ_F in CTMRG3DOctant). Two figures next to the newest file:
#   <run>_eigensolvers_runs.png   part 2 (whole runs): per (set, β) the time per iteration, the products ρ_F·v per iteration and |m| − m(reference solver) of every solver
#   <run>_eigensolvers_step.png   part 1 (one step on the same environment): time and number of products per F against F, warm (filled) and cold (open) start
const EIGEN_SOLVERS = [("subspace", :royalblue, :circle), ("block_lanczos", :seagreen, :diamond), ("dense_block_lanczos", :darkorange, :utriangle), ("dense_eigen", :crimson, :square)]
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
    @info "wrote $(save_figure(fig, pngpath(csv, "eigensolvers_runs")))"
end

function eigen_step_figure(rows, csv)
    solvers = [sv for sv in EIGEN_SOLVERS if any(r -> r["solver"] == sv[1], rows)]
    pt = plot(; title = "time of one P_c (s), fastest of the repetitions", xlabel = "F = χenv χpeps² D", ylabel = "time (s)", xscale = :log10, yscale = :log10, legend = :topleft, titlefontsize = 10)
    pn = plot(; title = "products ρ_F·v per F", xlabel = "F = χenv χpeps² D", ylabel = "products / F", xscale = :log10, yscale = :log10, legend = false, titlefontsize = 10)
    for (name, col, mark) in solvers, warm in ("true", "false")
        rr = sort([r for r in rows if r["solver"] == name && r["warm"] == warm]; by = r -> efloat(r, "F"))
        isempty(rr) && continue
        F = efloat.(rr, "F")
        kw = (; color = col, marker = mark, markersize = 6, markerstrokecolor = col, markerstrokewidth = 1.5, markercolor = warm == "true" ? col : :white,
              linestyle = warm == "true" ? :solid : :dash, linealpha = 0.5)
        plot!(pt, F, efloat.(rr, "time_s"); label = "$name, " * (warm == "true" ? "warm" : "cold"), kw...)
        plot!(pn, F, efloat.(rr, "products") ./ F; label = "", kw...)
    end
    fig = plot(pt, pn; layout = (1, 2), size = (1500, 650), left_margin = 8mm, bottom_margin = 8mm,
               plot_title = "CTMRG3DOctant, eigensolvers of ρ_F: one step on the same environment (filled = warm start, open = cold)")
    @info "wrote $(save_figure(fig, pngpath(csv, "eigensolvers_step")))"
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
    vb = Dict(r.beta => order(r) for r in newest_rows(r -> r.beta, filter(r -> r.case == EXPONENT_REFERENCE_CASE && r.D_CE == D && r.pepo == pepo && !occursin("failed", r.check), read_results("comparing_algorithms", model))))
    ref(β) = m.exact ? talapov_blote_magnetization(β) : get(vb, β, NaN)
    title = "$model, $pepo, :$projectors, (χenv, χpeps, D_CE) = ($(dims[1]), $(dims[2]), $D)"
    p1 = plot(; title, xlabel = "β", ylabel = "order parameter", legend = :outerright, legendfontsize = 6)
    p2 = plot(; title = "Error", xlabel = "β", ylabel = "order parameter - reference", legend = false)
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
            isempty(ok) || plot!(p, [r.beta for r in ok], f.(ok); color, style..., label = "P = $(P_label(P))" * (c[1].class ? ", class" : "") * (small ? "" : ", ($(d[1]), $(d[2]))"))
            isempty(bad) || scatter!(p, [r.beta for r in bad], f.(bad); color, marker = :xcross, markersize = 4, label = isempty(ok) ? "P = $(P_label(P))$(c[1].class ? ", class" : "") (not converged)" : "")
        end
        small && 0 < P < Inf && foreach(r -> push!(get!(points, r.beta, Tuple{Float64, Float64}[]), (P, order(r))), ok)
    end
    b = sort([x for x in bp if haskey(points, x[1])]; by = first)
    plot!(p1, first.(b), last.(b); color = :gray, linestyle = :dash, label = "BP")
    plot!(p2, first.(b), last.(b) .- ref.(first.(b)); color = :gray, linestyle = :dash, label = "")
    βs = sort(collect(keys(points)))
    plot!(p1, βs, ref.(βs); color = :black, linewidth = 2, label = m.exact ? "Exact" : "vbPEPS")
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

# check_vbpeps_diff_env: per set f and |m| against β, without (false) and with (true) the extra AD term
function plot_diff_env(rows, csv)
    panels = []
    for s in unique(setname.(rows))
        sel = [r for r in rows if setname(r) == s]
        p1 = plot(; title = "$s: f", xlabel = "β", ylabel = "f", legend = :bottomleft, titlefontsize = 9)
        p2 = plot(; title = "$s: |m|", xlabel = "β", ylabel = "|m|", legend = :topleft, titlefontsize = 9)
        βs = sort(unique(num.(sel, "beta")))
        plot_ising_references!(p2, minimum(βs) - 0.01, maximum(βs) + 0.01)
        for (d, col, sh) in (("false", :blue, :circle), ("true", :red, :utriangle))
            rr = sort([r for r in sel if r["diff_env"] == d]; by = r -> num(r, "beta"))
            isempty(rr) && continue
            lab = d == "false" ? "fixed environment" : "with the AD term"
            plot!(p1, num.(rr, "beta"), num.(rr, "f"); color = col, marker = sh, label = lab)
            plot!(p2, num.(rr, "beta"), abs.(num.(rr, "m")); color = col, marker = sh, label = lab)
        end
        push!(panels, p1, p2)
    end
    fig = plot(panels...; layout = (length(panels) ÷ 2, 2), size = (1200, 400 * length(panels) ÷ 2), left_margin = 6mm, bottom_margin = 6mm)
    @info "wrote $(save_figure(fig, pngpath(csv, "diff_env")))"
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

# check_vbpeps_decompositions (results.csv of a run folder): per network the time per CTMRG step of both methods against the sets (χenv, χpeps, D_CE),
# sorted by n = χenv · bond (size of enlarged corner that is decomposed, is nxn), and the speed-up t_dense / t_block-Krylov against n (> 1: block-Krylov is faster)
function plot_decompositions(rows, csv)
    rows = [r for r in rows if isfinite(num(r, "t_step_s")) && num(r, "t_step_s") > 0]
    dset(r) = "($(r["chi_env"]),$(r["chi_peps"]),$(r["D_CE"]))"
    panels = []
    speedups = []                       # (network, marker, [(n, t_dense / t_block-Krylov)])
    for (k, (network, marker)) in enumerate((("<psi|psi>", :circle), ("<psi|O|psi>", :square)))
        sub = [r for r in rows if r["network"] == network]
        isempty(sub) && continue
        sets = sort(unique(dset.(sub)); by = d -> (num(first(r for r in sub if dset(r) == d), "n"), d))
        xpos = Dict(d => i for (i, d) in enumerate(sets))
        p = plot(; title = "$network: time per CTMRG step", ylabel = "time per step (s)", yscale = :log10, legend = :topleft, titlefontsize = 10,
                 xticks = (1:length(sets), ["$d n=$(Int(num(first(r for r in sub if dset(r) == d), "n")))" for d in sets]), xrotation = 60,
                 xlims = (0.5, length(sets) + 0.5))
        for (method, col, dx) in (("dense", :darkorange, -0.08), ("block-Krylov", :royalblue, 0.08))
            rr = sort([r for r in sub if r["method"] == method]; by = r -> xpos[dset(r)])
            plot!(p, [xpos[dset(r)] + dx for r in rr], num.(rr, "t_step_s"); color = col, marker, linealpha = 0.4, label = method)
        end
        pairs = [(num(a, "n"), num(a, "t_step_s") / num(b, "t_step_s")) for a in sub for b in sub
                 if a["method"] == "dense" && b["method"] == "block-Krylov" && dset(a) == dset(b)]
        push!(speedups, (network, marker, pairs))
        push!(panels, p)
    end
    isempty(panels) && return @warn "check_vbpeps_decompositions: no finished set in $csv"
    # the speed-up against n: log axes with ticks at 1, 2, 5 × 10^k written as plain numbers, limits just around the data
    ns = [x for (_, _, ps) in speedups for (x, _) in ps]; rs = [y for (_, _, ps) in speedups for (_, y) in ps]
    ticks(lo, hi) = (t = [m * 10.0^e for e in floor(Int, log10(lo)):ceil(Int, log10(hi)) for m in (1, 2, 5) if lo <= m * 10.0^e <= hi];
                     (t, [x >= 1 ? string(round(Int, x)) : string(x) for x in t]))
    xl = (minimum(ns) / 1.25, maximum(ns) * 1.25); yl = (min(minimum(rs), 1.0) / 1.25, max(maximum(rs), 1.0) * 1.25)
    pr = plot(; title = "speed-up of block-Krylov: t_dense / t_block-Krylov (> 1: block-Krylov faster)", xlabel = "n = χenv · bond",
              ylabel = "t_dense / t_block-Krylov", xscale = :log10, yscale = :log10, legend = :topleft, titlefontsize = 10,
              xlims = xl, ylims = yl, xticks = ticks(xl...), yticks = ticks(yl...), minorgrid = true, minorgridalpha = 0.1)
    hline!(pr, [1.0]; color = :black, label = "")
    for (k, (network, marker, ps)) in enumerate(speedups)
        scatter!(pr, first.(ps), last.(ps); color = k, marker, label = network)
    end
    out = joinpath(dirname(csv), "decompositions_times.png")
    fig = plot(panels..., pr; layout = (1, length(panels) + 1), size = (2200, 700), left_margin = 14mm, bottom_margin = 24mm,
               plot_title = "fast vbPEPS (BetterPEPSKit): dense against block-Krylov, β = $(rows[1]["beta"]), $(rows[1]["steps"]) timed C4v CTMRG steps per set")
    @info "wrote $(save_figure(fig, out))"
end

# check_vbpeps_starts: per model, PEPO and (χenv, χpeps) with at least two starts the order parameter, its difference with the reference and the time per β, one curve per start
const START_CASES = [("bp", "BP", :darkgreen), ("cold", "k0 / k1", :royalblue), ("cold_guard", "k0 / k1, guard", :darkred), ("k20", "k20", :gray40), ("warm", "warm", :darkorange)]
function plot_vbpeps_starts(model)
    rows = filter(r -> isfinite(r.obs1), vcat(read_results("checks/check_vbpeps_starts", model), map(r -> merge(r, (; case = "bp")), filter(r -> r.case == "vbpeps_bp",
                  vcat(read_results("comparing_algorithms", model), read_results("scan_algorithms", model))))))
    for (D, pepo, χenv, χpeps) in sort(unique((r.D_CE, r.pepo, r.chi_env, r.chi_peps) for r in rows))
        set = filter(r -> (r.D_CE, r.pepo, r.chi_env, r.chi_peps) == (D, pepo, χenv, χpeps), rows)
        curves = [(label, color, sort(newest_rows(r -> r.beta, filter(r -> r.case == case, set)); by = r -> r.beta)) for (case, label, color) in START_CASES]
        curves = filter(c -> length(c[3]) >= 3, curves)
        length(curves) >= 2 || continue
        m = model_settings("$(model)_D$D")
        ref = model_reference(m)
        value(β) = ref === nothing ? NaN : something(ref.value(β), NaN)
        order(r) = order_parameter(m, r.obs1, r.obs2)
        p1 = plot(; title = "$model, (χenv, χpeps, D_CE) = ($χenv, $χpeps, $D)", xlabel = "β", ylabel = order_label(m), legend = :topleft)
        p2 = ref === nothing ? nothing : plot(; title = "Difference with $(ref.label)", xlabel = "β", ylabel = "$(order_label(m)) - $(ref.label)", legend = false)
        p3 = plot(; title = "Time per observation", xlabel = "β", ylabel = "time (s)", yscale = :log10, legend = false)
        ref === nothing || plot!(p1, reference_line(m, ref, extrema(r.beta for c in curves for r in c[3])...)...; color = :black, label = ref.label)
        for (label, color, rs) in curves
            βs = [r.beta for r in rs]
            for (p, y) in ((p1, order.(rs)), (p2, order.(rs) .- value.(βs)), (p3, [max(r.time_s, 0.1) for r in rs]))
                p === nothing || plot!(p, βs, y; color, label, marker = :circle, markersize = 3)
                bad = findall(r -> r.converged !== true || occursin("check failed", r.check), rs)
                p === nothing || isempty(bad) || scatter!(p, βs[bad], y[bad]; color, markershape = :xcross, markersize = 5, label = "")
            end
        end
        foreach(p -> p === nothing || vline!(p, [m.beta_c]; color = :gray, linestyle = :dot, label = ""), (p1, p2, p3))
        fig = panel_figure([p1, p2, p3]; layout = (1, ref === nothing ? 2 : 3), size = (ref === nothing ? 1300 : 1900, 500), left_margin = 8mm, bottom_margin = 8mm)
        @info "wrote $(save_figure(fig, joinpath(mkpath(model_data_dir("checks/check_vbpeps_starts", model)), "starts_$(χenv)_$(χpeps)_D$(D)_$pepo.png")))"
    end
end

# check_vbpeps_implementations: PEPSKit (Sander's vbPEPS, slow) against BetterPEPSKit (Lander's, fast). Two rows are the same observation if the PEPO, β and (χenv, χpeps, D_CE) agree;
# per implementation we take the newest run. Panels: |m| of both, time per cost-function call, and |Δf| and |Δ|m|| between them.
function plot_vbpeps_impls(model)
    task = "checks/check_vbpeps_implementations"
    fields = (; iterations = :iterations, time_s = :time_s, f = :f, m_re = :obs1, timed_out = :timed_out)
    all = filter(r -> isfinite(r.f) && isfinite(r.obs1), read_results(task, model))
    # rows as the plot below reads them: column => text
    asdict(r) = Dict(String(k) => string(getfield(r, c)) for (k, c) in Base.pairs(fields))
    key(r) = ("", r.pepo == "exact" ? "_exactpepo" : "", r.beta, string(r.chi_env), string(r.chi_peps), string(r.D_CE))
    newest(rr) = asdict(rr[argmax([r.run for r in rr])])
    pairs_ = []
    for k in unique(key.(all))
        a = [r for r in all if key(r) == k && r.case == "pepskit"]
        b = [r for r in all if key(r) == k && r.case == "betterpepskit"]
        (isempty(a) || isempty(b)) && continue
        push!(pairs_, (k, newest(a), newest(b)))
    end
    isempty(pairs_) && return @warn "vbPEPS implementations: no observation with rows of both PEPSKit and BetterPEPSKit for $model"
    pairs = sort!(pairs_; by = p -> (parse.(Int, (p[1][4], p[1][5], p[1][6])), p[1][3]))
    labels = ["($(k[4]),$(k[5]),$(k[6])) β=$(k[3])" * (endswith(k[2], "_exactpepo") ? " ex" : "") for (k, _, _) in pairs]
    percall(r) = num(r, "time_s") / max(num(r, "iterations"), 1)
    done(r) = r["timed_out"] != "true"
    # x axis = β; the observations of one set (χenv, χpeps, D_CE) have one colour; PEPSKit = filled, BetterPEPSKit = hollow, × = timed out
    group_of(p) = (p[1][1], p[1][2], (p[1][4], p[1][5], p[1][6]))
    groups = sort(unique(group_of.(pairs)); by = g -> (parse.(Int, g[3]), g[1], g[2]))
    several_cases = length(unique(g[1] for g in groups)) > 1
    glabel(g) = "($(join(g[3], ",")))" * (endswith(g[2], "_exactpepo") ? " exact PEPO" : "") * (several_cases ? " $(g[1])" : "")
    colours = [:royalblue, :darkorange, :seagreen, :purple, :crimson, :goldenrod]
    both = [done(p[2]) && done(p[3]) for p in pairs]
    floor_d = 1e-16     # a difference of zero is drawn at this height, with a triangle
    df = [max(abs(num(p[2], "f") - num(p[3], "f")), floor_d) for p in pairs]
    dm = [max(abs(abs(num(p[2], "m_re")) - abs(num(p[3], "m_re"))), floor_d) for p in pairs]
    ytop = 10.0^ceil(log10(3 * max(maximum(df), maximum(dm))))
    betas = sort(unique(p[1][3] for p in pairs))
    common = (; xlims = (minimum(betas) - 0.01, maximum(betas) + 0.01), titlefontsize = 10, legendfontsize = 7)
    diff_common = (; yscale = :log10, ylims = (floor_d / 10, ytop), legend = false, common...)
    p_m = plot(; title = "|m|", xlabel = "β", ylabel = "|m|", legend = :topleft, common...)
    p_t = plot(; title = "time per cost-function call (s)", xlabel = "β", yscale = :log10, legend = false, common...)
    p_df = plot(; title = "|Δf| = |f(PEPSKit) − f(BetterPEPSKit)|", xlabel = "β", diff_common...)
    p_dm = plot(; title = "||m|(PEPSKit) − |m|(BetterPEPSKit)|", diff_common...)
    cross!(p, x, y, mask) = any(mask) && scatter!(p, x[mask], y[mask]; marker = :x, markersize = 4, markercolor = :black, markerstrokecolor = :black, markerstrokewidth = 1, label = "")
    for (gi, g) in enumerate(groups)
        col = colours[mod1(gi, length(colours))]
        js = [j for j in eachindex(pairs) if group_of(pairs[j]) == g]
        x = [pairs[j][1][3] for j in js]
        rP = [pairs[j][2] for j in js]; rB = [pairs[j][3] for j in js]
        outP = .!done.(rP); outB = .!done.(rB)
        # time per call: both implementations at the same β, joined by a vertical line
        for (xi, a, b) in zip(x, rP, rB)
            plot!(p_t, [xi, xi], [percall(a), percall(b)]; color = col, linealpha = 0.5, label = "")
        end
        scatter!(p_t, x, percall.(rP); marker = :circle, markersize = 4, markercolor = col, markerstrokecolor = col, label = "")
        scatter!(p_t, x, percall.(rB); marker = :circle, markersize = 4, markercolor = :white, markerstrokecolor = col, markerstrokewidth = 1.2, label = "")
        cross!(p_t, x, percall.(rP), outP); cross!(p_t, x, percall.(rB), outB)
        # |m|: the two overlap, the hollow ring (BetterPEPSKit) lies around the small filled dot (PEPSKit), which we draw again on top of the ring
        mP = abs.(num.(rP, "m_re")); mB = abs.(num.(rB, "m_re"))
        plot!(p_m, x, mP; color = col, linealpha = 0.4, marker = :circle, markersize = 3, markercolor = col, markerstrokecolor = col, label = "$(glabel(g)) PEPSKit")
        plot!(p_m, x, mB; color = col, linealpha = 0.4, marker = :circle, markersize = 6, markercolor = :white, markerstrokecolor = col, markerstrokewidth = 1.2, label = "$(glabel(g)) BetterPEPSKit")
        scatter!(p_m, x, mP; marker = :circle, markersize = 3, markercolor = col, markerstrokecolor = col, label = "")
        cross!(p_m, x, mP, outP); cross!(p_m, x, mB, outB)
        # the differences: × = a run timed out; a triangle = the difference is below floor_d
        for (p, d) in ((p_df, df), (p_dm, dm))
            y = d[js]
            scatter!(p, x, y; marker = [yi <= floor_d ? :dtriangle : :circle for yi in y], markersize = 4, markercolor = col, markerstrokecolor = col, label = "")
            cross!(p, x, y, .!both[js])
        end
    end
    scatter!(p_m, [NaN], [NaN]; marker = :x, markersize = 4, markercolor = :black, markerstrokecolor = :black, markerstrokewidth = 1, label = "timed out")
    for p in (p_df, p_dm)
        hline!(p, [floor_d]; color = :gray, linestyle = :dot, label = "")
        annotate!(p, maximum(betas), 5 * floor_d, text("▼ = identical (below $(floor_d))", 7, :gray, :right))
    end
    outdir = mkpath(model_data_dir(task, model))
    out = joinpath(outdir, "pepskit_vs_betterpepskit.png")
    fig = plot(p_m, p_t, p_dm, p_df; layout = @layout([a b [c; d]]), size = (1900, 620), left_margin = 8mm, bottom_margin = 18mm,
               plot_title = "vbPEPS: PEPSKit against BetterPEPSKit, the same observation and start state")
    @info "wrote $(save_figure(fig, out))"
    println("\n===== vbPEPS: PEPSKit against BetterPEPSKit (newest run of each per observation) =====")
    println(rpad("observation", 26), rpad("case", 12), rpad("calls P / B", 14), rpad("s per call P / B (×)", 26), rpad("f P", 16), rpad("f B", 16), rpad("|Δf|", 10),
            rpad("|m| P", 12), rpad("|m| B", 12), "timed out P / B")
    for (j, (k, a, b)) in enumerate(pairs)
        println(rpad(labels[j], 26), rpad(k[1], 12), rpad("$(a["iterations"]) / $(b["iterations"])", 14),
                rpad(@sprintf("%.2f / %.2f (%.1f)", percall(a), percall(b), percall(a) / percall(b)), 26), rpad(@sprintf("%.10f", num(a, "f")), 16), rpad(@sprintf("%.10f", num(b, "f")), 16),
                rpad(@sprintf("%.1e", df[j]), 10), rpad(@sprintf("%.6f", abs(num(a, "m_re"))), 12), rpad(@sprintf("%.6f", abs(num(b, "m_re"))), 12),
                "$(a["timed_out"]) / $(b["timed_out"])")
    end
end

selected(check) = isempty(CHECKS) || check in CHECKS
for (check, f) in (("check_ctmrg3d_init", plot_init), ("check_ctmrg3d_eigensolvers", plot_eigensolvers), ("check_vbpeps_diff_env", plot_diff_env),
                   ("check_ctmrg3d_west_updates", plot_west_updates), ("check_vbpeps_decompositions", plot_decompositions))
    selected(check) || continue
    d = data_of(check)
    d === nothing && continue
    try
        f(d...)
    catch err
        @error "$check: the plot failed (we continue with the next check)" exception = (err, catch_backtrace())
    end
end
for (check, f) in (("check_vbpeps_starts", plot_vbpeps_starts), ("check_vbpeps_implementations", plot_vbpeps_impls)), model in models_with_results("checks/$check")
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
