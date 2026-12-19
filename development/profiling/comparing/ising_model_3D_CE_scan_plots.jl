# Plots of the bond-dimension scan (submit_scan.sh): per method |m| against β for the top set (run ending in _big_<method>) and every smaller set
# (runs ending in _scan_<method>_<dims>), with Talapov-Blöte and BP, and the difference to Talapov-Blöte. The legend gives the core hours of every set.

ENV["GKSwstype"] = "nul"

using TensorKit
using TensorKitTensors
using MPSKit
using PEPSKit
using ClusterExpansions
using Plots
using LinearAlgebra

include(joinpath(@__DIR__, "..", "tools", "save_figure.jl"))   # save_figure: screen and thesis versions (PDF)
include(joinpath(@__DIR__, "..", "tools", "compare_tools.jl"))
include(joinpath(@__DIR__, "..", "..", "reference", "ising_3d_reference.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
const RESULTS_FILE = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "profiling", "comparing", "hortense_results.csv"))
const OUT_DIR = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "profiling", "comparing", "scan_plots"))
const METHODS = ["svd", "oblique", "octantunweighted", "octantsigmaweighted", "octantleadweighted", "vbpepsbp", "vbpepsbpc", "vbpepsguard", "vbpepsk20"]
# The top set of a method whose big-compare run does not end in _big_<method>: the end of the run name and the start of the run names (the old k20 runs)
const TOP_SETS = Dict("vbpepsk20" => (; suffix = "_big_vbpeps", runs = ["20261124_1134", "20261126_0857"]))
const BETA_RANGE = (0.19, 0.255)
const BETA_RANGES = Dict("vbpepsbpc" => (0.2195, 0.2255))   # methods with their own β range (the near-βc scan)
# core hours of a set: the sum of the times of its observations (without compilation) × the cores of the jobs of submit_scan.sh
const CORES = Dict("CTMRG3D" => 4, "vbPEPS" => 3)
const ZOOM_METHODS = ["vbpepsbp", "vbpepsbpc"]     # these methods get a y range of the difference panel that fits only their own points (the BP line may leave it)
const ZOOM_PAD = 0.1                  # free space above and below the points, as a fraction of their range
const M_ZOOM_METHODS = ["vbpepsbpc"]   # these methods get a y range of the magnetization panel that fits only their own points (the BP line leaves it)
const COLOR_SCHEME = :turbo           # ordered colour scale for the sets (small → large); a wide range of hues
const COLOR_SPAN = (0.05, 0.95)       # the part of the scale we use (leaves out the very dark ends)
const EXCLUDE_SETS = Dict("vbpepsk20" => [(32, 6), (32, 7)])   # (χenv, χpeps) of a method that we leave out of its figure
const PILOT_METHODS = ["vbpepsbpc"]   # methods whose pilot runs (_pilot_) are drawn too; per β the newest row wins, so a later scan run replaces its pilot
# ======================================================================================================================

magnetization(r) = hypot(r.m_re, r.m_im)
not_converged(r) = r.converged === false || r.timed_out || (r.algorithm == "vbPEPS" && !(isempty(r.check) || startswith(r.check, "ok")))

top_set(r, method) = haskey(TOP_SETS, method) ? endswith(r.run, TOP_SETS[method].suffix) && any(p -> startswith(r.run, p), TOP_SETS[method].runs) :
                                                endswith(r.run, "_big_$method")

beta_range(method) = get(BETA_RANGES, method, BETA_RANGE)
core_hours(rs) = sum(r.time_s * get(CORES, r.algorithm, 1) for r in rs if isfinite(r.time_s); init = 0.0) / 3600

# the rows of every set of a method: the newest row per β of all runs with the same ending (as the big plots), only cold cases
function method_sets(rows_all, method)
    lo, hi = beta_range(method)
    sets = Dict{Tuple{Int, Int}, Vector{Any}}()
    for r in rows_all
        (top_set(r, method) || occursin("_scan_$(method)_", r.run) ||
         (method in PILOT_METHODS && occursin("_pilot_$(method)_", r.run))) || continue
        (occursin("cold", r.case) && isfinite(r.m_re) && lo <= r.β <= hi) || continue
        (r.chienv, r.chipeps) in get(EXCLUDE_SETS, method, Tuple{Int, Int}[]) && continue
        push!(get!(sets, (r.chienv, r.chipeps), Any[]), r)
    end
    out = Dict{Tuple{Int, Int}, Vector{Any}}()
    for (k, rs) in sets
        newest = Dict{Float64, Any}()
        for r in rs
            b = round(r.β; digits = 8)
            (!haskey(newest, b) || r.run > newest[b].run) && (newest[b] = r)
        end
        out[k] = sort(collect(values(newest)); by = r -> r.β)
    end
    return out
end

function main()
    rows = read_ising_results(RESULTS_FILE)
    mkpath(OUT_DIR)
    for method in METHODS
        βr = beta_range(method)
        # a fine grid, with extra points just above βc where Talapov-Blöte rises steeply
        near = βc_ising ./ (1 .- 10 .^ range(-9, -2; length = 200))
        βs = sort(unique([collect(range(βr..., length = 400)); filter(b -> βr[1] <= b <= βr[2], near); βc_ising]))
        tb = talapov_blote_magnetization.(βs)
        bethe = ClusterExpansions.bethe_ising_magnetization.(βs)
        sets = method_sets(rows, method)
        isempty(sets) && (@info "no runs for $method"; continue)
        keys_sorted = sort(collect(keys(sets)); by = k -> (k[2], k[1]))
        cols = [get(cgrad(COLOR_SCHEME), x) for x in range(COLOR_SPAN...; length = max(length(keys_sorted), 2))]
        p_m = plot(; xlabel = "β", ylabel = "|⟨σᶻ⟩|", title = "$method: magnetization", legend = false, xlims = βr)
        p_d = plot(; xlabel = "β", ylabel = "|m| − m (Talapov-Blöte)", title = "$method: difference to Talapov-Blöte", legend = :topright, legendfontsize = 7, xlims = βr)
        plot!(p_m, βs, tb; color = :black, label = "")
        plot!(p_m, βs, bethe; color = :gray, linestyle = :dash, label = "")
        hline!(p_d, [0.0]; color = :black, label = "Talapov-Blöte")
        plot!(p_d, βs, bethe .- tb; color = :gray, linestyle = :dash, label = "BP")
        all_d, all_m = Float64[], Float64[]
        for (i, k) in enumerate(keys_sorted)
            rs = sets[k]
            b = [r.β for r in rs]; m = magnetization.(rs); d = m .- talapov_blote_magnetization.(b)
            plot!(p_m, b, m; color = cols[i], marker = :circle, markersize = 3, label = "")
            plot!(p_d, b, d; color = cols[i], marker = :circle, markersize = 3, label = "(χenv, χpeps) = $k, $(round(core_hours(rs); digits = 1)) core h")
            append!(all_d, d)
            append!(all_m, m)
            bad = findall(not_converged, rs)
            isempty(bad) || scatter!(p_d, b[bad], d[bad]; color = cols[i], markershape = :xcross, markersize = 5, label = "")
            isempty(bad) || scatter!(p_m, b[bad], m[bad]; color = cols[i], markershape = :xcross, markersize = 5, label = "")
        end
        vline!(p_m, [βc_ising]; color = :gray, linestyle = :dot, label = "")
        vline!(p_d, [βc_ising]; color = :gray, linestyle = :dot, label = "")
        if method in ZOOM_METHODS && !isempty(all_d)
            lo, hi = extrema(all_d)
            pad = ZOOM_PAD * max(hi - lo, 1.0e-3)
            ylims!(p_d, (lo - pad, hi + pad))
        end
        if method in M_ZOOM_METHODS && !isempty(all_m)
            hi = maximum(all_m)
            ylims!(p_m, (-ZOOM_PAD * hi, (1 + ZOOM_PAD) * hi))
        end
        out = save_figure(compare_figure([p_m, p_d], "bond-dimension scan, $method, exact PEPO, cold start; cross = not converged"; height = 520),
                joinpath(OUT_DIR, "scan_$method.png");
                thesis_label = l -> l in ("Talapov-Blöte", "BP") ? "" : replace(l, "(χenv, χpeps) = " => "", " core h" => " c.h."))
        @info "Plot saved: $out"
    end
    return nothing
end

main()