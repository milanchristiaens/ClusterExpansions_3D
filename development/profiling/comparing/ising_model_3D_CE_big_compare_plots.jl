# Plots of the big compare runs (3D Ising, g = 0, exact PEPO) from the Hortense results file: |m| against β of several runs together (left) and the difference to the MC fit L = ∞ (right).
# We build the figures up step by step (MC line alone, then one more curve per figure), so that every run is seen against the reference.

ENV["GKSwstype"] = "nul"     # no plot window: the plots are only saved to a file

using TensorKit
using TensorKitTensors
using MPSKit
using PEPSKit
using ClusterExpansions
using Plots
using LinearAlgebra

include(joinpath(@__DIR__, "..", "tools", "save_figure.jl"))   # save_figure: PDF and PNG
include(joinpath(@__DIR__, "..", "tools", "compare_tools.jl"))                          # read_ising_results, compare_figure, βc_ising
include(joinpath(@__DIR__, "..", "..", "reference", "ising_3d_reference.jl"))           # talapov_blote_magnetization

# ======================================================================================================================
# Settings
# ======================================================================================================================
const RESULTS_FILE = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "profiling", "comparing", "hortense_results.csv"))
const OUT_DIR = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "profiling", "comparing", "big_compare_plots"))

# The curves: a run is found by the end of its run name (and, if runs is given, by the start of its name). The newest such run gives the case and the
# dimensions; for every β we take the newest row of all such runs with the same case and dimensions (so a later job with extra β adds to the curve).
# A curve without rows is left out. In the legend: label: (χenv, χpeps, D_CE).
const VBPEPS_SUFFIX = "_big_vbpeps"
const SERIES = [
    (; key = :svd,          suffix = "_big_svd",                 label = "SVD (P = 0.5)",   color = :royalblue),
    (; key = :oblique,      suffix = "_big_oblique",             label = "Oblique",         color = :crimson),
    (; key = :unweighted,   suffix = "_big_octantunweighted",    label = "Octant (unw.)",   color = :olive),
    (; key = :sigma,        suffix = "_big_octantsigmaweighted", label = "Octant (sigma)",  color = :teal),
    (; key = :lead,         suffix = "_big_octantleadweighted",  label = "Octant (lead)",   color = :purple),
    (; key = :vbpeps_bp,    suffix = "_big_vbpepsbp",            label = "VbPEPS (BP start)", color = :darkgreen),
    (; key = :vbpeps_guard, suffix = "_big_vbpepsguard",         label = "VbPEPS (guard)",  color = :darkred),
    (; key = :vbpeps,       suffix = VBPEPS_SUFFIX,              label = "VbPEPS (unguard)", color = :darkorange),
    # the old vbPEPS: start after 20 power steps, no fresh check, cold
    (; key = :vbpeps_k20,   suffix = VBPEPS_SUFFIX,              label = "VbPEPS (k = 20)", color = :gray40, runs = ["20261124_1134", "20261126_0857"],
       linestyle = :dot, marker = :utriangle),
]
const LEGEND_FONTSIZE = 7

# The results file does not say whether LBFGS of a vbPEPS observation converged: here we list, per run (end of the run name), the β where the job log says
# that it stopped at the iteration cap or without progress (‖∇f‖ above the tolerance)
const LOG_NOT_CONVERGED = Dict("_small_bpk" => [0.21, 0.215, 0.22])

# The figures: file name, the curves in it, and whether the Bethe / BP line is in it
const FIGURES = [
    (; file = "1_mc_fit",                   series = Symbol[],                              bethe = false),
    (; file = "2_svd",                      series = [:svd],                                bethe = false),
    (; file = "3_svd_bethe",                series = [:svd],                                bethe = true),
    (; file = "4_oblique",                  series = [:svd, :oblique],                      bethe = true),
    (; file = "5_octant_unweighted",        series = [:svd, :oblique, :unweighted],          bethe = true),
    (; file = "6_octant_sigmaweighted",     series = [:svd, :oblique, :unweighted, :sigma],  bethe = true),
    (; file = "7_octant_leadweighted",      series = [:svd, :oblique, :unweighted, :sigma, :lead], bethe = true),
    (; file = "8_leadweighted_vbpeps",      series = [:svd, :oblique, :lead, :vbpeps_bp, :vbpeps_guard, :vbpeps, :vbpeps_k20], bethe = true),
]

# The same axes in every figure
const BETA_RANGE = (0.19, 0.255)
const M_YLIMS = (-0.02, 0.85)
const DIFF_YLIMS = (-0.6, 0.7)

# Markers: a small dot per observation, a small cross on top of it when the observation did not converge, timed out or has an unphysical f
const DOT_SIZE = 3
const CROSS_SIZE = 5
const CROSS_STROKE = 1
const CROSS_EPS_CTMRG = 1.0e-5
const CROSS_GRAD_VBPEPS = 1.0e-4

# The legend sits in the difference panel, in its empty lower right; the colours are the same in the magnetization panel
const LEGEND_POSITION = :bottomright

# ======================================================================================================================
# Data
# ======================================================================================================================
in_series(r, s) = endswith(r.run, s.suffix) && (!haskey(s, :runs) || any(p -> startswith(r.run, p), s.runs))
latest_run(rows, s) = (runs = unique(r.run for r in rows if in_series(r, s)); isempty(runs) ? nothing : maximum(runs))

magnetization(r) = hypot(r.m_re, r.m_im)
flagged(r) = occursin("unphysical", r.check) || occursin("check failed", r.check) || occursin("stopped (no progress)", r.check)   # unphysical f, failed fresh-f check, no progress
log_not_converged(r) = any(endswith(r.run, k) && any(b -> isapprox(b, r.β), v) for (k, v) in LOG_NOT_CONVERGED)
# vbPEPS timed out without a known gradient but with a passed fresh-f check: no cross but an open marker (rows without a fresh check get a cross)
open_marker(r) = r.algorithm == "vbPEPS" && r.timed_out && occursin("Δf", r.check) && !flagged(r) && isnan(r.eps)
# a cross: flagged, or not converged with ϵ (CTMRG3D) or the gradient (vbPEPS) above CROSS_EPS_CTMRG / CROSS_GRAD_VBPEPS (or not known)
not_converged(r) = flagged(r) || log_not_converged(r) ||
                   (!open_marker(r) && r.converged !== true && !(r.eps <= (r.algorithm == "vbPEPS" ? CROSS_GRAD_VBPEPS : CROSS_EPS_CTMRG)))

# The rows of every curve inside BETA_RANGE, sorted by β, with the dimensions (and the CE PEPO, if it is not the exact one) in the label
function load_series(rows_all)
    data = Dict{Symbol, Any}()
    for s in SERIES
        run = latest_run(rows_all, s)
        if run === nothing
            @info "No run ending in $(s.suffix) in $RESULTS_FILE: $(s.label) is left out"
            continue
        end
        ref = first(r for r in rows_all if r.run == run)
        same(r) = in_series(r, s) && r.case == ref.case && (r.chienv, r.chipeps, r.D_CE, r.setting) == (ref.chienv, ref.chipeps, ref.D_CE, ref.setting)
        newest = Dict{Float64, Any}()
        for r in rows_all
            (same(r) && isfinite(r.m_re) && BETA_RANGE[1] <= r.β <= BETA_RANGE[2]) || continue
            k = round(r.β; digits = 8)
            (!haskey(newest, k) || r.run > newest[k].run) && (newest[k] = r)
        end
        rows = sort(collect(values(newest)); by = r -> r.β)
        isempty(rows) && continue
        exact = endswith(rows[1].setting, "_exactpepo")
        label = "$(s.label): ($(rows[1].chienv), $(rows[1].chipeps), $(rows[1].D_CE))" * (exact ? "" : " CE")
        data[s.key] = merge(s, (; run = run, rows = rows, label = label, exact = exact))
        @info "$(s.label): runs $(join(unique(r.run for r in rows), ", ")), $(length(rows)) β, $(count(not_converged, rows)) not converged, timed out or unphysical f"
    end
    return data
end

# ======================================================================================================================
# Figures
# ======================================================================================================================
function make_figure(spec, data, βs)
    p_m = plot(; xlabel = "β", ylabel = "|⟨σᶻ⟩|", title = "magnetization (g = 0: 0 below βc)", legend = false, xlims = BETA_RANGE, ylims = M_YLIMS)
    p_d = plot(; xlabel = "β", ylabel = "|m| − m (Talapov-Blöte)", title = "difference to the Talapov-Blöte reference", legend = LEGEND_POSITION, legendfontsize = LEGEND_FONTSIZE, xlims = BETA_RANGE, ylims = DIFF_YLIMS)

    mc = talapov_blote_magnetization.(βs)
    plot!(p_m, βs, mc; color = :black, linewidth = 1.5, label = "")
    hline!(p_d, [0.0]; color = :black, linewidth = 1.5, label = "Talapov-Blöte")

    if spec.bethe
        bethe = ClusterExpansions.bethe_ising_magnetization.(βs)
        plot!(p_m, βs, bethe; color = :gray, linewidth = 1.5, linestyle = :dash, label = "")
        plot!(p_d, βs, bethe .- mc; color = :gray, linewidth = 1.5, linestyle = :dash, label = "BP")
    end

    n_curves = 0
    for key in spec.series
        haskey(data, key) || continue
        s = data[key]
        n_curves += 1
        b = [r.β for r in s.rows]
        m = magnetization.(s.rows)
        d = m .- talapov_blote_magnetization.(b)
        style = (; color = s.color, marker = get(s, :marker, :circle), linestyle = get(s, :linestyle, :solid), markersize = DOT_SIZE)
        plot!(p_m, b, m; style..., label = "")
        plot!(p_d, b, d; style..., label = s.label)
        idx = findall(not_converged, s.rows)
        if !isempty(idx)
            scatter!(p_m, b[idx], m[idx]; color = s.color, markershape = :xcross, markersize = CROSS_SIZE, markerstrokewidth = CROSS_STROKE, label = "")
            scatter!(p_d, b[idx], d[idx]; color = s.color, markershape = :xcross, markersize = CROSS_SIZE, markerstrokewidth = CROSS_STROKE, label = "")
        end
        idx = findall(r -> open_marker(r) && !not_converged(r), s.rows)
        if !isempty(idx)
            scatter!(p_m, b[idx], m[idx]; markershape = :circle, markercolor = :white, markerstrokecolor = s.color, markersize = CROSS_SIZE, label = "")
            scatter!(p_d, b[idx], d[idx]; markershape = :circle, markercolor = :white, markerstrokecolor = s.color, markersize = CROSS_SIZE, label = "")
        end
    end
    n_curves > 0 && scatter!(p_d, Float64[], Float64[]; color = :gray, markershape = :xcross, markersize = CROSS_SIZE, markerstrokewidth = CROSS_STROKE, label = "not converged, timed out or unphysical f")
    n_curves > 0 && scatter!(p_d, Float64[], Float64[]; markershape = :circle, markercolor = :white, markerstrokecolor = :gray, markersize = CROSS_SIZE,
                             label = "vbPEPS timed out, fresh check passed")

    vline!(p_m, [βc_ising]; color = :gray, linestyle = :dot, label = "")
    vline!(p_d, [βc_ising]; color = :gray, linestyle = :dot, label = "")

    all_exact = all(data[k].exact for k in spec.series if haskey(data, k))
    all_cold = all(endswith(r.case, "_cold") for k in spec.series if haskey(data, k) for r in data[k].rows)
    title = "3D Ising model, g = 0, " * (all_exact ? "exact PEPO (D_CE = 2), " : "PEPO kind per curve in the legend, ") *
            (all_cold ? "cold start" : "warm start, cold near βc") * " (dotted gray = βc)"
    return compare_figure([p_m, p_d], title; height = 520)
end

function main()
    isfile(RESULTS_FILE) || error("$RESULTS_FILE does not exist")
    data = load_series(read_ising_results(RESULTS_FILE))
    mkpath(OUT_DIR)
    βs = collect(range(BETA_RANGE[1], BETA_RANGE[2]; length = 400))
    for spec in FIGURES
        missing_keys = [k for k in spec.series if !haskey(data, k)]
        isempty(missing_keys) || @info "Figure $(spec.file): no data for $(join(missing_keys, ", ")), left out of this figure"
        @info "Plot saved: $(save_figure(make_figure(spec, data, βs), joinpath(OUT_DIR, spec.file * ".png")))"
    end
    return nothing
end

main()