# Plots of the BP comparison (models_3D_CE_bp_compare.jl): per model the order parameter (|⟨σᶻ⟩| or ρs = |⟨b⟩|²) and a second panel (⟨σˣ⟩, ρ = ⟨n⟩, or
# for bh_b the direction of ⟨b⟩) against β, one curve per case (CTMRG3D, vbPEPS; the newest run of a case gives its dims, and per β we take the newest
# row with those dims), BP dashed, the estimate of βc, and for the transverse-field Ising model the QMC reference (0 below βc, L → ∞ above it).
# BP at larger D_CE (models_3D_CE_bp_dce.jl): a band over BAND_CASES and a line for the largest D_CE present.
# The x axis is compressed above the observation β of a model (marked with //): the betas_high get XBREAK_SHARE of its width.
# The old vbPEPS (start after 20 power steps, no fresh check; run OLD_VBPEPS_RUN) is drawn as its own case for comparison.

ENV["GKSwstype"] = "nul"

using Plots
using Printf
include(joinpath(@__DIR__, "..", "tools", "save_figure.jl"))   # save_figure: screen and thesis versions (PDF)

include(joinpath(@__DIR__, "..", "..", "initial_pepos", "model_pepos.jl"))   # beta_c of the models

# ======================================================================================================================
# Settings
# ======================================================================================================================
const RESULTS_FILE = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "profiling", "comparing", "models_3D_CE_results.csv"))
const QMC_FILE = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "reference", "tfim3d_qmc.csv"))
const OUT_DIR = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "profiling", "comparing", "models_bp_plots"))
const COLORS = Dict("bp" => :gray, "svd_P05" => :royalblue, "svd_P0" => :crimson, "svdclass_P0" => :darkorange,
                    "octantunweighted" => :olive, "octantsigmaweighted" => :teal, "octantleadweighted" => :purple,
                    "vbpeps_warm" => :saddlebrown, "vbpeps_cold" => :sandybrown, "vbpeps_guard" => :darkred, "vbpeps_k20" => :gray40,
                    "vbpeps_bp" => :darkgreen)
const HIDE_CASES = ["svd_P0", "svdclass_P0", "octantsigmaweighted", "octantunweighted", "vbpeps_guard", "vbpeps_cold", "vbpeps_warm"]          # cases we leave out of the plots# legend: the name of every case and the order of the cases (cases not in CASE_ORDER come last)
const LABELS = Dict("bp" => "BP", "svd_P05" => "SVD (P = 0.5)", "svd_P0" => "SVD (P = 0)", "svdclass_P0" => "SVD (P = 0, Class)",
                    "octantleadweighted" => "Octant (lead)", "octantsigmaweighted" => "Octant (sigma)", "octantunweighted" => "Octant (unw.)",
                    "vbpeps_bp" => "VbPEPS (BP start)", "vbpeps_guard" => "VbPEPS (guard)", "vbpeps_cold" => "VbPEPS (unguard)", "vbpeps_warm" => "VbPEPS (warm)", "vbpeps_k20" => "VbPEPS (k = 20)")
const CASE_ORDER = ["bp", "svd_P05", "svd_P0", "svdclass_P0", "octantleadweighted", "octantsigmaweighted", "octantunweighted",
                    "vbpeps_bp", "vbpeps_guard", "vbpeps_cold", "vbpeps_warm", "vbpeps_k20"]
const SPLIT_CASES = ["octantfold", "octantfull", "octantgeneral"]   # one curve per (χenv, χpeps) for these cases
const EXTRA_COLORS = [:deeppink, :orangered, :gold3, :steelblue, :black]   # cases without a colour in COLORS
const MODEL_FROM_RUN = Dict("bh_a" => "20261222_1200")   # older rows of these models are left out (another PEPO)
const LEGEND_FONTSIZE = 7
const CASE_DIMS = Dict("octantleadweighted" => ("17", "5", "3"))   # (χenv, χpeps, D_CE) we plot for these cases instead of the dims of their newest run
# runs from this run name on replace the older runs of these cases completely (other β); a case without such a run keeps its older rows
const FROM_RUN = Dict(c => "20261202_1500" for c in ("octantunweighted", "octantsigmaweighted", "octantleadweighted", "vbpeps_cold"))
# a cross: a failed check, "stopped (no progress)", or not converged with ϵ (CTMRG3D) or the gradient (vbPEPS) above these
const CROSS_EPS_CTMRG = 1.0e-5
const CROSS_GRAD_VBPEPS = 1.0e-4
# QMC reference: m∞ from ⟨m²⟩_L = m∞² + c / L³ (L ≥ QMC_L_MIN, at least 3 L), only further than QMC_MARGIN above βc; 0 below βc
const QMC_L_MIN = 16
const QMC_MARGIN = 0.005
const ANGLE_MIN_B = 0.02               # bh_b: no direction where |⟨b⟩| is smaller than this
const BAND_CASES = ["bp_DCE5", "bp_DCE6", "bp_DCE7", "bp_DCE8"]   # BP at larger D_CE: the spread over these as a band, the largest D_CE present as a line
const XBREAK_SHARE = 0.2               # share of the x axis for the betas_high (beyond the break)
# the vbpeps_cold rows of this run (prefix of the run name) become the case vbpeps_k20: the old vbPEPS, (16,5,3), start after 20 power steps, no fresh check
const OLD_VBPEPS_RUN = "20261128_1725"
# ======================================================================================================================

function read_csv(path)
    lines = readlines(path)
    names = Symbol.(split(lines[1], ','))
    rows = [Dict(zip(names, split(l, ','; limit = length(names)))) for l in lines[2:end] if !isempty(strip(l)) && l != lines[1]]
    return rows
end
num(s) = isempty(s) ? NaN : parse(Float64, s)

# vbPEPS timed out without a known gradient but with a passed fresh-f check: no cross but an open marker (rows without a fresh check, as vbpeps_k20, get a cross)
open_marker(r) = r[:algorithm] == "vbPEPS" && occursin("timed out", r[:check]) && occursin("Δf", r[:check]) && !occursin("check failed", r[:check]) &&
                 isnan(num(r[:eps_last]))

function crossed(r)
    c = r[:check]
    (occursin("check failed", c) || occursin("unphysical", c) || occursin("stopped (no progress)", c)) && return true
    open_marker(r) && return false
    (r[:algorithm] == "BP" || r[:converged] == "true") && return false
    ϵ = num(r[:eps_last])
    return !(ϵ <= (r[:algorithm] == "vbPEPS" ? CROSS_GRAD_VBPEPS : CROSS_EPS_CTMRG))
end

# per case: the rows from FROM_RUN on (if there are any), the dims of its newest run (or of CASE_DIMS), and per β the newest row with those dims
function newest(rows)
    dims(r) = (r[:chi_env], r[:chi_peps], r[:D_CE])
    recent = Set(r[:case] for r in rows if haskey(FROM_RUN, r[:case]) && r[:run] >= FROM_RUN[r[:case]])
    rows = filter(r -> !(r[:case] in recent) || r[:run] >= FROM_RUN[r[:case]], rows)
    last_run = Dict{String, Any}()
    for r in rows
        (!haskey(last_run, r[:case]) || r[:run] > last_run[r[:case]][:run]) && (last_run[r[:case]] = r)
    end
    best = Dict{Tuple{String, Float64}, Any}()
    for r in rows
        d = get(CASE_DIMS, r[:case], nothing)
        d in Set(dims(x) for x in rows if x[:case] == r[:case]) || (d = dims(last_run[r[:case]]))
        dims(r) == d || continue
        k = (r[:case], num(r[:beta]))
        (!haskey(best, k) || r[:run] > best[k][:run]) && (best[k] = r)
    end
    return collect(values(best))
end

# QMC rows of g: of several rows with the same L and β the last one in the file (the newest run)
function qmc_rows(g)
    isfile(QMC_FILE) || return nothing
    best = Dict{Tuple{Int, Float64}, Any}()
    for r in read_csv(QMC_FILE)
        isapprox(num(r[:g]), g) && (best[(parse(Int, r[:L]), num(r[:beta]))] = r)
    end
    return isempty(best) ? nothing : best
end

# per β the largest L (raw points), and the reference: 0 below βc, m∞ of the fit above βc + QMC_MARGIN
function qmc_points(g, βc)
    best = qmc_rows(g)
    best === nothing && return nothing
    βs = sort(unique(k[2] for k in keys(best)))
    raw = [(β, best[(maximum(k[1] for k in keys(best) if k[2] == β), β)]) for β in βs]
    ref_β, ref_m = Float64[], Float64[]
    for β in βs
        β < βc && (push!(ref_β, β); push!(ref_m, 0.0); continue)
        β < βc + QMC_MARGIN && continue
        Ls = sort([k[1] for k in keys(best) if k[2] == β && k[1] >= QMC_L_MIN])
        length(Ls) >= 3 || continue
        x = [1 / L^3 for L in Ls]
        y = [num(best[(L, β)][:m_rms])^2 for L in Ls]
        a = ([ones(length(x)) x] \ y)[1]
        push!(ref_β, β); push!(ref_m, sqrt(max(a, 0.0)))
    end
    return (; β = first.(raw), m = [num(r[:m_abs]) for (_, r) in raw], sx = [num(r[:sx]) for (_, r) in raw],
            Ls = sort(unique(maximum(k[1] for k in keys(best) if k[2] == β) for β in βs)), ref_β, ref_m)
end

# the settings of a model name of the results file (nothing: not in MODELS): tfim_g4.5_once has those of tfim_g4.5
row_settings(model) = (m = replace(replace(model, Regex("_($(join(PEPO_METHODS, "|")))(_w[0-9.]+)?\$") => ""), r"_D\d+$" => ""); haskey(MODELS, m) ? model_settings(m) : nothing)

# Compressed x axis: β up to the largest observation β of the model (betas, betas_octvb) as they are, the betas_high squeezed into XBREAK_SHARE of
# the width. Returns the map, the ticks (positions, labels) and the position of the break (nothing: no break).
function x_axis(model)
    m = row_settings(model)
    m === nothing && return (; f = identity, ticks = :auto, xbreak = nothing, lims = :auto)
    obs = vcat(m.betas, get(m, :betas_octvb, Float64[]))
    lo, b = minimum(obs), maximum(obs)
    high = m.betas_high
    (isempty(high) || maximum(high) <= b) && return (; f = identity, ticks = :auto, xbreak = nothing, lims = :auto)
    s = XBREAK_SHARE / (1 - XBREAK_SHARE) * (b - lo) / (maximum(high) - b)
    f(x) = x <= b ? x : b + (x - b) * s
    steps = [0.005, 0.01, 0.02, 0.05, 0.1]
    step = steps[something(findfirst(>=((b - lo) / 6), steps), length(steps))]   # about 6 ticks before the break
    lows = collect(ceil(lo / step) * step:step:b + 1.0e-9)
    ticks = (vcat(lows, f.(high)), vcat([@sprintf("%g", round(x; digits = 3)) for x in lows], [@sprintf("%g", x) for x in high]))
    pad = 0.03 * (f(maximum(high)) - lo)
    return (; f, ticks, xbreak = (b + f(minimum(high))) / 2, lims = (lo - pad, f(maximum(high)) + pad))
end

# a line does not cross the break: NaN between the last point before and the first point after it
function cut_at(xb, x, y)
    (xb === nothing || isempty(x)) && return x, y
    i = findfirst(>(xb), x)
    (i === nothing || i == 1) && return x, y
    return vcat(x[1:(i - 1)], NaN, x[i:end]), vcat(y[1:(i - 1)], NaN, y[i:end])
end

function main()
    rows = filter(r -> !(r[:case] in HIDE_CASES) && !startswith(r[:run], "0_pscan"), read_csv(RESULTS_FILE))   # the P scan has its own figures (models_3D_CE_pscan_plots.jl)
    for r in rows
        r[:case] == "vbpeps_cold" && startswith(r[:run], OLD_VBPEPS_RUN) && (r[:case] = SubString("vbpeps_k20"))
        r[:case] in SPLIT_CASES && (r[:case] = SubString("$(r[:case]) ($(r[:chi_env]), $(r[:chi_peps]))"))
    end
    filter!(r -> r[:run] >= get(MODEL_FROM_RUN, r[:model], ""), rows)
    mkpath(OUT_DIR)
    for model in sort(unique(r[:model] for r in rows))
        rs = newest(filter(r -> r[:model] == model && isfinite(num(r[:obs1])), rows))
        kind = rs[1][:obs1_name]           # sz (Ising), Sz (hard-core bosons as spins), n (Bose-Hubbard)
        ising = kind == "sz"
        spins = kind == "Sz" && !startswith(model, "bh_b")      # the spin models: ⟨S⟩² instead of |⟨b⟩|²
        X = x_axis(model)
        p1 = plot(; xlabel = "β", ylabel = ising ? "|⟨σᶻ⟩|" : spins ? "⟨Sᶻ⟩² + ⟨Sˣ⟩²" : "ρs = |⟨b⟩|²", title = model, legend = :bottomright, legendfontsize = LEGEND_FONTSIZE)
        p2 = plot(; xlabel = "β", ylabel = ising ? "⟨σˣ⟩" : spins ? "angle of ⟨S⟩ to the Sᶻ axis (°)" : kind == "Sz" ? "angle of ⟨b⟩ to the field axis (°), δ = 0.002" : "ρ = ⟨n⟩",
                  title = model, legend = false)
        # the two plotted quantities of a set of rows
        function quantities(c)
            x1, x2 = num.(getindex.(c, :obs1)), num.(getindex.(c, :obs2))
            o1 = ising ? abs.(x1) : kind == "Sz" ? x1 .^ 2 .+ x2 .^ 2 : abs2.(x2)
            o2 = ising ? x2 : kind == "Sz" ? [hypot(a, b) < ANGLE_MIN_B ? NaN : atand(abs(b), abs(a)) for (a, b) in zip(x1, x2)] : x1
            return o1, o2
        end
        band = filter(r -> r[:case] in BAND_CASES && r[:check] == "ok", rs)   # only converged BP
        if !isempty(band)
            βs = sort(unique(num.(getindex.(band, :beta))))
            dces = sort(unique(parse.(Int, getindex.(band, :D_CE))))            # the D_CE this model has
            for (k, p) in enumerate((p1, p2))
                vals = [quantities(filter(r -> num(r[:beta]) == β, band))[k] for β in βs]
                ok = [filter(!isnan, v) for v in vals]
                lo, hi = [isempty(v) ? NaN : minimum(v) for v in ok], [isempty(v) ? NaN : maximum(v) for v in ok]
                # one band on each side of the break
                parts = X.xbreak === nothing ? [trues(length(βs))] : [X.f.(βs) .< X.xbreak, X.f.(βs) .> X.xbreak]
                for (j, sel) in enumerate(parts)
                    any(sel) || continue
                    plot!(p, X.f.(βs[sel]), hi[sel]; fillrange = lo[sel], fillalpha = 0.25, linealpha = 0, color = :gray,
                          label = j == 1 ? "BP: ($(first(dces))–$(last(dces)))" : "")
                end
            end
            c = sort(filter(r -> r[:case] == "bp_DCE$(last(dces))", band); by = r -> num(r[:beta]))
            if !isempty(c)
                o1, o2 = quantities(c)
                plot!(p1, cut_at(X.xbreak, X.f.(num.(getindex.(c, :beta))), o1)...; color = :black, linestyle = :dashdot, label = "BP: ($(c[1][:D_CE]))")
                plot!(p2, cut_at(X.xbreak, X.f.(num.(getindex.(c, :beta))), o2)...; color = :black, linestyle = :dashdot, label = "")
            end
        end
        others = sort(filter(c -> !haskey(COLORS, c) && !(c in BAND_CASES), unique(String(r[:case]) for r in rs)))
        color(case) = get(COLORS, case, EXTRA_COLORS[mod1(something(findfirst(==(case), others), 1), end)])
        for case in sort(unique(r[:case] for r in rs); by = c -> (something(findfirst(==(c), CASE_ORDER), length(CASE_ORDER) + 1), c))
            case in BAND_CASES && continue
            c = sort(filter(r -> r[:case] == case, rs); by = r -> num(r[:beta]))
            β = X.f.(num.(getindex.(c, :beta)))
            o1, o2 = quantities(c)
            style = case == "bp" ? (; linestyle = :dash, marker = :none) : case == "vbpeps_k20" ? (; linestyle = :dot, marker = :utriangle, markersize = 3) :
                    (; marker = :circle, markersize = 3)
            # the methods may have their own dims (equal budgets): (χenv, χpeps, D_CE) of the rows in the legend; BP its D_CE
            dims = case == "bp" ? "($(c[1][:D_CE]))" : startswith(case, r"octantfold|octantfull|octantgeneral") ? "D_CE $(c[1][:D_CE])" : join(unique("($(r[:chi_env]), $(r[:chi_peps]), $(r[:D_CE]))" for r in c), "; ")
            label = "$(get(LABELS, case, case)): $dims"
            plot!(p1, cut_at(X.xbreak, β, o1)...; color = color(case), label, style...)
            plot!(p2, cut_at(X.xbreak, β, o2)...; color = color(case), label, style...)
            # crosses and open markers in both panels
            bad = findall(crossed, c)
            open = findall(open_marker, c)
            for (p, o) in ((p1, o1), (p2, o2))
                isempty(bad) || scatter!(p, β[bad], o[bad]; color = color(case), markershape = :xcross, markersize = 5, label = "")
                isempty(open) || scatter!(p, β[open], o[open]; markershape = :circle, markercolor = :white, markerstrokecolor = color(case),
                                          markersize = 5, label = "")
            end
        end
        m = row_settings(model)
        βc = m === nothing ? nothing : m.beta_c
        if βc !== nothing
            vline!(p1, [X.f(βc)]; color = :black, linestyle = :dot, label = "βc")
            vline!(p2, [X.f(βc)]; color = :black, linestyle = :dot, label = "")
        end
        if ising && βc !== nothing && !is_layered(m)
            q = qmc_points(m.g, βc)
            if q !== nothing
                lo, hi = q.ref_β .< βc, q.ref_β .> βc
                any(lo) && plot!(p1, X.f.([minimum(q.ref_β[lo]), βc]), [0.0, 0.0]; color = :black, linewidth = 1.5, label = "QMC reference")
                any(hi) && plot!(p1, cut_at(X.xbreak, X.f.(q.ref_β[hi]), q.ref_m[hi])...; color = :black, linewidth = 1.5, marker = :diamond, markersize = 3, label = any(lo) ? "" : "QMC reference")
                # σˣ hardly depends on L: the value of the largest L is our L → ∞ reference
                plot!(p2, cut_at(X.xbreak, X.f.(q.β), q.sx)...; color = :black, linewidth = 1.5, marker = :diamond, markersize = 3, label = "QMC reference (largest L)")
            end
        end
        if X.xbreak !== nothing
            for p in (p1, p2)
                plot!(p; xticks = X.ticks, xlims = X.lims)
                vline!(p, [X.xbreak]; color = :gray, linewidth = 0.5, label = "")
                annotate!(p, X.xbreak, ylims(p)[1], text("//", 12, :black))
            end
        end
        plt = panel_figure([p1, p2]; layout = (1, 2), size = (1400, 520), margin = 5Plots.mm, left_margin = 12Plots.mm)
        @info "Plot saved: $(save_figure(plt, joinpath(OUT_DIR, "$model.png")))"
    end
    return nothing
end

main()
