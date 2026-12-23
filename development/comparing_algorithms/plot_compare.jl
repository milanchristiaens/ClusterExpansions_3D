# Figures of the comparison of the algorithms (run_ctmrg.jl, run_vbpeps.jl): per model and PEPO the order parameter against β, the difference with the reference and the second observable, one curve per case.
# A case is drawn at the dims of its newest run, with the newest row per β; the figure is data/comparing_algorithms/<model>/compare_D<D_CE>_<pepo>.
# The x axis is compressed above the β near the transition (marked with //): the betas_high get XBREAK_SHARE of its width.

ENV["GKSwstype"] = "nul"

using ClusterExpansions: bethe_ising_magnetization
using LinearAlgebra, Plots, Printf
include(joinpath(@__DIR__, "..", "tools", "save_figure.jl"))
include(joinpath(@__DIR__, "..", "tools", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "reference", "references.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
const PLOT_MODELS = String[]           # empty: every model with results
# the cases in the order of the legend: name, label, colour (cases that are not in the list come last)
const CASE_STYLES = [
    ("bp", "BP", :gray), ("svd_P05", "SVD (P = 0.5)", :royalblue), ("svd_P0", "SVD (P = 0)", :lightskyblue), ("svdclass_P0", "SVD (P = 0, class)", :darkorange),
    ("oblique", "Oblique", :crimson), ("octantleadweighted", "Octant (lead)", :purple), ("octantsigmaweighted", "Octant (sigma)", :teal), ("octantunweighted", "Octant (unw.)", :olive),
    ("octantgeneral", "Octant (general)", :mediumorchid), ("octantfold", "Octant (hybrid)", :deeppink), ("octantfull", "Octant (full cube)", :orangered), ("vbpeps_bp", "VbPEPS", :darkgreen),
]
const EXTRA_COLORS = [:gold3, :steelblue, :black, :saddlebrown]
const HIDE_CASES = ["octant", "svd_P0", "svd_P0long", "svdclass_P0", "octantsigmaweighted", "octantunweighted", "bp_DCE5", "bp_DCE6", "bp_DCE7", "bp_DCE8"]
const CASE_DIMS = Dict("octantleadweighted" => (17, 5))       # (χenv, χpeps) of a case instead of the dims of its newest run, when it has rows there
# runs from this name on replace the older rows of these cases completely (they have other β)
const FROM_RUN = Dict(c => "20261202_1500" for c in ("octantunweighted", "octantsigmaweighted", "octantleadweighted"))
# Figures for a talk, in the subfolder steps: the reference alone, then BP, then one more of these cases per figure
const STEPS = Dict("tfim_g0" => ["svd_P05", "oblique", "octantunweighted", "octantsigmaweighted", "octantleadweighted", "vbpeps_bp"])
# a cross: a failed check, no progress, or not converged with ϵ (CTMRG3D) or the gradient (vbPEPS) above these
const CROSS_EPS_CTMRG = 1.0e-5
const CROSS_GRAD_VBPEPS = 1.0e-4
const XBREAK_SHARE = 0.2               # share of the x axis for the betas_high (beyond the break)
const LEGEND_FONTSIZE = 7
# ======================================================================================================================

# vbPEPS timed out without a known gradient but with a passed fresh-f check: no cross but an open marker
open_marker(r) = r.algorithm == "vbPEPS" && r.timed_out === true && occursin("Δf", r.check) && !occursin("check failed", r.check) && isnan(r.eps_last)
crossed(r) = any(t -> occursin(t, r.check), ("check failed", "unphysical", "stopped (no progress)")) ||
             (!open_marker(r) && r.algorithm != "BP" && r.converged !== true && !(r.eps_last <= (r.algorithm == "vbPEPS" ? CROSS_GRAD_VBPEPS : CROSS_EPS_CTMRG)))

dims(r) = (r.chi_env, r.chi_peps)
function case_curve(case, rows)
    recent = filter(r -> r.run >= get(FROM_RUN, case, ""), rows)
    isempty(recent) || (rows = recent)
    d = get(CASE_DIMS, case, nothing)
    d in dims.(rows) || (d = dims(rows[argmax([r.run for r in rows])]))
    rows = sort(newest_rows(r -> round(r.beta; digits = 8), filter(r -> dims(r) == d, rows)); by = r -> r.beta)
    k = findfirst(s -> s[1] == case, CASE_STYLES)
    label = (k === nothing ? case : CASE_STYLES[k][2]) * (case == "bp" ? "" : ": ($(d[1]), $(d[2]))")
    return (; case, rows, label, color = k === nothing ? nothing : CASE_STYLES[k][3], order = something(k, length(CASE_STYLES) + 1))
end
function all_curves(rows)
    curves = sort([case_curve(c, filter(r -> r.case == c, rows)) for c in unique(r.case for r in rows)]; by = c -> (c.order, c.case))
    n = 0
    return map(c -> c.color === nothing ? merge(c, (; color = EXTRA_COLORS[mod1(n += 1, end)])) : c, curves)
end

# Compressed x axis: the β up to the largest of betas as they are, those above squeezed into XBREAK_SHARE of the width. Returns the map, the ticks and the position of the break (nothing: no break)
function x_axis(m, βs)
    lo, b = min(minimum(βs), minimum(m.betas)), maximum(vcat(m.betas, near_betas(m)))
    high = sort(unique(filter(>(b), βs)))
    if isempty(high)
        pad = 0.03 * (maximum(βs) - lo)
        return (; f = identity, ticks = :auto, xbreak = nothing, lims = (lo - pad, maximum(βs) + pad))
    end
    s = XBREAK_SHARE / (1 - XBREAK_SHARE) * (b - lo) / (maximum(high) - b)
    f(x) = x <= b ? x : b + (x - b) * s
    steps = [0.005, 0.01, 0.02, 0.05, 0.1]
    step = steps[something(findfirst(>=((b - lo) / 6), steps), length(steps))]
    lows = collect(ceil(lo / step) * step:step:b + 1.0e-9)
    marks = length(high) > 3 ? high[[1, end]] : high
    ticks = (vcat(lows, f.(marks)), vcat([@sprintf("%g", round(x; digits = 3)) for x in lows], [@sprintf("%g", x) for x in marks]))
    pad = 0.03 * (f(maximum(high)) - lo)
    return (; f, ticks, xbreak = (b + f(minimum(high))) / 2, lims = (lo - pad, f(maximum(high)) + pad))
end
# a line does not cross the break: NaN between the last point before and the first point after it
function broken_line(X, βs, ys)
    x = X.f.(βs)
    i = X.xbreak === nothing ? nothing : findfirst(>(X.xbreak), x)
    (i === nothing || i == 1) && return x, ys
    return vcat(x[1:(i - 1)], NaN, x[i:end]), vcat(ys[1:(i - 1)], NaN, ys[i:end])
end

second_label(m) = m.kind === :ising ? "⟨σˣ⟩" : m.kind === :bose_hubbard ? "⟨n⟩" : m.kind === :xy_field ? "⟨Sᶻ⟩" : "Angle of ⟨S⟩ to the field axis (°)"
second_value(m, r) = m.kind in (:ising,) ? r.obs2 : m.kind in (:bose_hubbard, :xy_field) ? r.obs1 : hypot(r.obs1, r.obs2) < 0.02 ? NaN : atand(abs(r.obs2), abs(r.obs1))

# One figure of these curves; X and lims (the y range of every panel, from all curves) are the same for the steps
function figure(m, name, curves, ref, X, lims)
    order(r) = order_parameter(m, r.obs1, r.obs2)
    difference(r) = (v = ref.value(r.beta); v === nothing ? NaN : order(r) - v)
    lo, hi = X.βs[1], X.βs[end]
    p1 = plot(; xlabel = "β", ylabel = order_label(m), title = name, legend = :bottomright, legendfontsize = LEGEND_FONTSIZE, ylims = lims[1])
    p2 = ref === nothing ? nothing : plot(; xlabel = "β", ylabel = "$(order_label(m)) - $(ref.label)", title = "Difference with $(ref.label)", legend = false, ylims = lims[2])
    p3 = any(r -> isfinite(second_value(m, r)), r for c in curves for r in c.rows) && !(m.kind === :ising && m.g == 0) ? plot(; xlabel = "β", ylabel = second_label(m), legend = false) : nothing
    if ref !== nothing
        plot!(p1, broken_line(X, reference_line(m, ref, lo, hi)...)...; color = :black, linewidth = 1.5, label = ref.label)
        hline!(p2, [0.0]; color = :black, linewidth = 1.5, label = "")
        p3 === nothing || isempty(ref.second) || plot!(p3, broken_line(X, first.(ref.second), last.(ref.second))...; color = :black, linewidth = 1.5, marker = :diamond, markersize = 3, label = "")
    end
    for c in curves
        βs = [r.beta for r in c.rows]
        style = c.case == "bp" ? (; linestyle = :dash) : (; marker = :circle, markersize = 3)
        for (p, y) in ((p1, order), (p2, difference), (p3, r -> second_value(m, r)))
            p === nothing && continue
            ys = [y(r) for r in c.rows]
            plot!(p, broken_line(X, βs, ys)...; c.color, c.label, style...)
            bad, open = findall(crossed, c.rows), findall(open_marker, c.rows)
            isempty(bad) || scatter!(p, X.f.(βs[bad]), ys[bad]; c.color, markershape = :xcross, markersize = 5, label = "")
            isempty(open) || scatter!(p, X.f.(βs[open]), ys[open]; markershape = :circle, markercolor = :white, markerstrokecolor = c.color, markersize = 5, label = "")
        end
    end
    ps = filter(!isnothing, [p1, p2, p3])
    for p in ps
        vline!(p, [X.f(m.beta_c)]; color = :gray, linestyle = :dot, label = p === p1 ? "βc" : "")
        plot!(p; xticks = X.ticks, xlims = X.lims)
        X.xbreak === nothing && continue
        vline!(p, [X.xbreak]; color = :gray, linewidth = 0.5, label = "")
        annotate!(p, X.xbreak, ylims(p)[1], text("//", 12, :black))
    end
    return panel_figure(ps; layout = (1, length(ps)), size = (700 * length(ps), 520), margin = 5Plots.mm, left_margin = 12Plots.mm)
end

function plot_group(model, D, pepo, rows)
    m = model_settings("$(model)_D$D")
    out = model_data_dir("comparing_algorithms", model)
    all = all_curves(rows)
    # tfim_g0: BP is known in closed form
    if m.kind === :ising && m.g == 0
        βs = collect(range(extrema(r.beta for r in rows)...; length = 200))
        bp = (; case = "bp", label = "BP", color = :gray, order = 0, rows = [(; algorithm = "BP", beta = β, obs1 = bethe_ising_magnetization(β), obs2 = NaN, check = "ok", converged = true, eps_last = 0.0, timed_out = false) for β in βs])
        all = vcat(bp, filter(c -> c.case != "bp", all))
    end
    ref = model_reference(m)
    βs = sort(unique(r.beta for c in all for r in c.rows))
    X = merge(x_axis(m, βs), (; βs))
    range_of(v) = (v = filter(isfinite, v); isempty(v) ? :auto : (pad = 0.05 * (maximum(v) - minimum(v) + 1.0e-3); (minimum(v) - pad, maximum(v) + pad)))
    order(r) = order_parameter(m, r.obs1, r.obs2)
    lims = (range_of([order(r) for c in all for r in c.rows]), ref === nothing ? :auto : range_of([something(ref.value(r.beta), NaN) |> v -> order(r) - v for c in all for r in c.rows]))
    name = "$model, D_CE = $D" * (pepo == "exact" ? " (exact)" : ", $(replace(pepo, "_dbeta" => ", Δβ = "))")
    shown = filter(c -> !(c.case in HIDE_CASES), all)
    println("saved ", save_figure(figure(m, name, shown, ref, X, lims), joinpath(out, "compare_D$(D)_$pepo.png")))
    steps = filter(!isnothing, [findfirst(c -> c.case == s, all) for s in get(STEPS, model, String[])])
    isempty(steps) && return nothing
    mkpath(joinpath(out, "steps"))
    for k in -1:length(steps)
        curves = k < 0 ? [] : vcat(filter(c -> c.case == "bp", all), all[steps[1:k]])
        println("saved ", save_figure(figure(m, name, curves, ref, X, lims), joinpath(out, "steps", "$(k + 1)_$(k < 0 ? "reference" : k == 0 ? "bp" : all[steps[k]].case)_D$(D)_$pepo.png")))
    end
    return nothing
end

function main()
    models = isempty(PLOT_MODELS) ? models_with_results("comparing_algorithms") : PLOT_MODELS
    isempty(models) && println("no results in $(joinpath(DATA_DIR, "comparing_algorithms"))")
    for model in models
        rows = filter(r -> isfinite(r.obs1), read_results("comparing_algorithms", model))
        for (D, pepo) in sort(unique((r.D_CE, r.pepo) for r in rows))
            try
                plot_group(model, D, pepo, filter(r -> r.D_CE == D && r.pepo == pepo, rows))
            catch err
                @error "$model, D_CE $D, $pepo: no figure" exception = (err, catch_backtrace())
            end
        end
    end
    return nothing
end

main()
