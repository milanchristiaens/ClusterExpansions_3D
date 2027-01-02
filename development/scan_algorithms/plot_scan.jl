# Figures of the bond-dimension scans (submit_scan.sh): per model, PEPO and case the order parameter against β for every (χenv, χpeps), and its difference with the reference (without a reference:
# with the largest set). Close to βc the reference of the tfim models is the fit of the QMC with the critical exponent (critical_fit of references.jl), the gray band is its error. The set of the comparison of the algorithms is one more point of the scan. scan_<case>: the β of the comparison of the algorithms without betas_high; near_<case>: the runs around βc. The legend gives the core hours of every set: the evolution of the PEPO
# plus the contraction (only the contraction when the PEPO is exact).

ENV["GKSwstype"] = "nul"

using ClusterExpansions: bethe_ising_magnetization
using LinearAlgebra, Plots
include(joinpath(@__DIR__, "..", "tools", "save_figure.jl"))
include(joinpath(@__DIR__, "..", "tools", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "reference", "references.jl"))
include(joinpath(@__DIR__, "..", "tools", "pepo_cost.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
const PLOT_MODELS = String[]                      # empty: every model with scans
const INCLUDE_COMPARE = true                      # also the sets of data/comparing_algorithms
const EXCLUDE_SETS = Dict{Tuple{String, String}, Vector{Tuple{Int, Int}}}()   # (model, case) => (χenv, χpeps) that we leave out
const EXCLUDE_CASES = ["oblique"]                # cases without a figure: the oblique projectors without class are replaced by obliqueclass
const PEPOS = r"^(exact|bp_beta)"                 # only the PEPOs of these truncation methods
const NEAR_RANGE = (0.99, 1.018)                  # β/βc of the figures near_*
const MIN_POINTS = 5                              # a set needs this many β in the range (near_*: NEAR_MIN_POINTS)
const MIN_SETS = 3                                # a figure scan_* needs this many sets (near_*: 2)
const NEAR_MIN_POINTS = 6
const COLOR_SCHEME = :turbo                       # ordered colours, small → large set
const COLOR_SPAN = (0.05, 0.95)
const PAD = 0.1                                   # free space around the points, as a fraction of their range
# ======================================================================================================================

not_converged(r) = r.converged !== true || r.timed_out === true || !startswith(r.check, "ok") || occursin("check failed", r.check) || occursin("unphysical", r.check)

# the runs around βc: those with a correlation length, and the scans vbpepsbpc
near_run(r) = isfinite(r.xi_psipsi) || occursin("vbpepsbpc", r.run)
# the figures near_* only have the runs of KIND=near, so that all their sets have the same settings
near_settings(r) = isfinite(r.xi_psipsi) && !occursin("vbpepsbpc", r.run)

# (χenv, χpeps) => the newest row per β
function sets_of(rows, lo, hi, minimum_points)
    sets = Dict{Tuple{Int, Int}, Vector{Any}}()
    for r in newest_rows(r -> (r.chi_env, r.chi_peps, round(r.beta; digits = 8)), filter(r -> lo <= r.beta <= hi, rows))
        push!(get!(sets, (r.chi_env, r.chi_peps), Any[]), r)
    end
    filter!(p -> length(p[2]) >= minimum_points, sets)
    foreach(rs -> sort!(rs; by = r -> r.beta), values(sets))
    return sets
end

function plot_sets(model, D, pepo, case, rows, bp_rows, (lo, hi), minimum_points, minimum_sets, prefix)
    m = model_settings("$(model)_D$D")
    sets = sets_of(rows, lo, hi, minimum_points)
    length(sets) >= minimum_sets || return nothing
    ks = sort(collect(keys(sets)); by = k -> (k[2], k[1]))
    order(r) = order_parameter(m, r.obs1, r.obs2)
    ref = model_reference(m)
    fit, near = critical_fit(m, ref), prefix == "near"
    largest = Dict(round(r.beta; digits = 8) => order(r) for r in sets[last(ks)])
    value(β) = something(ref === nothing ? get(largest, round(β; digits = 8), nothing) : near && fit !== nothing ? fit.value(β) : ref.value(β), NaN)
    ref_label = ref === nothing ? "$(last(ks))" : near && fit !== nothing ? "fit of QMC" : ref.label
    p1 = plot(; xlabel = "β", ylabel = order_label(m), title = "$model, $case", legend = false, xlims = (lo, hi))
    p2 = plot(; xlabel = "β", ylabel = "$(order_label(m)) - $ref_label", title = "Difference with $ref_label", legend = :topright, legendfontsize = 7, xlims = (lo, hi))
    if fit === nothing
        ref === nothing || plot!(p1, reference_line(m, ref, lo, hi)...; color = :black, label = "")
    else
        # a fine grid, denser just above βc, and the QMC points
        βs = sort(unique([Base.range(lo, hi; length = 400); filter(β -> lo <= β <= hi, fit.beta_c ./ (1 .- 10 .^ Base.range(-7, -2; length = 100)))]))
        plot!(p1, βs, fit.value.(βs); color = :black, label = "")
        qmc = filter(p -> lo <= p[1] <= hi, ref.points)
        errors = (; yerror = ref.error.(first.(qmc)), color = :black, markershape = :diamond, markersize = 3, markerstrokecolor = :black)
        scatter!(p1, first.(qmc), last.(qmc); errors..., label = "")
        if near
            band = reduce(hcat, [collect(fit.limits(β) .- fit.value(β)) for β in βs])
            plot!(p2, βs, band[1, :]; fillrange = band[2, :], color = :gray, fillalpha = 0.3, linewidth = 0, label = "error of the fit")
            scatter!(p2, first.(qmc), last.(qmc) .- fit.value.(first.(qmc)); errors..., label = "QMC")
        end
    end
    hline!(p2, [0.0]; color = :black, label = ref_label)
    # BP
    if m.kind === :ising && m.g == 0
        βs = collect(Base.range(lo, hi; length = 400)); bp = bethe_ising_magnetization.(βs)
    else
        b = sort(newest_rows(r -> round(r.beta; digits = 8), filter(r -> lo <= r.beta <= hi, bp_rows)); by = r -> r.beta)
        βs, bp = [r.beta for r in b], order.(b)
    end
    if !isempty(βs)
        plot!(p1, βs, bp; color = :gray, linestyle = :dash, label = "")
        plot!(p2, βs, bp .- value.(βs); color = :gray, linestyle = :dash, label = "BP")
    end
    cols = [get(cgrad(COLOR_SCHEME), x) for x in Base.range(COLOR_SPAN...; length = max(length(ks), 2))]
    ms, ds = Float64[], Float64[]
    for (i, k) in enumerate(ks)
        b = [r.beta for r in sets[k]]; o = order.(sets[k]); d = o .- value.(b)
        plot!(p1, b, o; color = cols[i], marker = :circle, markersize = 3, label = "")
        plot!(p2, b, d; color = cols[i], marker = :circle, markersize = 3, label = "(χenv, χpeps) = $k, $(cost_label(pepo_core_hours(model, D, pepo, b), core_hours(sets[k])))")
        bad = findall(not_converged, sets[k])
        isempty(bad) || scatter!(p1, b[bad], o[bad]; color = cols[i], markershape = :xcross, markersize = 5, label = "")
        isempty(bad) || scatter!(p2, b[bad], d[bad]; color = cols[i], markershape = :xcross, markersize = 5, label = "")
        append!(ms, o); append!(ds, filter(isfinite, d))
    end
    # the ranges follow the points of the sets; the BP line may leave the panel
    limits(v) = (pad = PAD * max(maximum(v) - minimum(v), 1.0e-3); (minimum(v) - pad, maximum(v) + pad))
    ylims!(p1, limits(ms))
    isempty(ds) || ylims!(p2, limits(ds))
    foreach(p -> vline!(p, [near && fit !== nothing ? fit.beta_c : m.beta_c]; color = :gray, linestyle = :dot, label = ""), (p1, p2))
    fig = panel_figure([p1, p2]; layout = (1, 2), size = (1600, 520), margin = 6Plots.mm, bottom_margin = 8Plots.mm, left_margin = 8Plots.mm)
    path = joinpath(mkpath(model_data_dir("scan_algorithms", model)), "$(prefix)_$(case)_D$(D)_$pepo.png")
    println("saved ", save_figure(fig, path; thesis_label = l -> l in (ref_label, "BP", "QMC", "error of the fit") ? "" : replace(l, "(χenv, χpeps) = " => "", " core h" => " c.h.")))
    return nothing
end

function main()
    for model in (isempty(PLOT_MODELS) ? models_with_results("scan_algorithms") : PLOT_MODELS)
        rows = read_results("scan_algorithms", model)
        INCLUDE_COMPARE && append!(rows, read_results("comparing_algorithms", model))
        filter!(r -> isfinite(r.obs1) && !(r.case in EXCLUDE_CASES) && occursin(PEPOS, r.pepo), rows)
        for (D, pepo, case) in sort(unique((r.D_CE, r.pepo, r.case) for r in rows if r.algorithm != "BP"))
            group = filter(r -> r.D_CE == D && r.pepo == pepo && r.case == case && !(dims_of(r) in get(EXCLUDE_SETS, (model, case), Tuple{Int, Int}[])), rows)
            bp = filter(r -> r.algorithm == "BP" && r.case == "bp" && r.D_CE == D && r.pepo == pepo, rows)
            m = model_settings("$(model)_D$D")
            general = spread_betas(m)
            wide = filter(r -> !near_run(r) && any(β -> isapprox(β, r.beta; atol = 1.0e-9), general), group)
            plot_sets(model, D, pepo, case, wide, bp, extrema(setdiff(general, m.betas_high)) .* (0.99, 1.01), MIN_POINTS, MIN_SETS, "scan")
            plot_sets(model, D, pepo, case, filter(near_settings, group), bp, NEAR_RANGE .* m.beta_c, NEAR_MIN_POINTS, 2, "near")
        end
    end
    return nothing
end
dims_of(r) = (r.chi_env, r.chi_peps)

main()
