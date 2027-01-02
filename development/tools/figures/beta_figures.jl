# What the figures of the observables against β have in common (plot_compare.jl, plot_scan_vbpeps.jl): which points get a cross, the second observable, and the x axis with a break between the β
# near the transition and the high β.

# a cross: a failed check, no progress, or not converged with ϵ (CTMRG3D) or the gradient (vbPEPS) above these
const CROSS_EPS_CTMRG = 1.0e-5
const CROSS_GRAD_VBPEPS = 1.0e-4
const XBREAK_SHARE = 0.2               # share of the x axis for the betas_high (beyond the break)

# vbPEPS timed out without a known gradient but with a passed fresh-f check: no cross but an open marker
open_marker(r) = r.algorithm == "vbPEPS" && r.timed_out === true && occursin("Δf", r.check) && !occursin("check failed", r.check) && isnan(r.eps_last)
crossed(r) = any(t -> occursin(t, r.check), ("check failed", "unphysical", "stopped (no progress)")) ||
             (!open_marker(r) && r.algorithm != "BP" && r.converged !== true && !(r.eps_last <= (r.algorithm == "vbPEPS" ? CROSS_GRAD_VBPEPS : CROSS_EPS_CTMRG)))

dims(r) = (r.chi_env, r.chi_peps)
const CASE_DIMS = Dict("octantleadweighted" => (17, 5))       # (χenv, χpeps) of a case instead of the dims of its newest run, when it has rows there
function case_dims(case, rows)
    d = get(CASE_DIMS, case, nothing)
    return d in dims.(rows) ? d : dims(rows[argmax([r.run for r in rows])])
end

# Compressed x axis: the β from lo to b (the largest of betas) as they are, those above squeezed into XBREAK_SHARE of the width. Returns the map, the ticks and the position of the break (nothing: no break)
function x_axis(m, βs; lo = min(minimum(βs), minimum(m.betas)), b = maximum(vcat(m.betas, near_betas(m))))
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
# The same with the break before the last β, when it lies far from the others
function x_axis_last(m, βs)
    βs = sort(unique(βs))
    far = length(βs) > 2 && βs[end] - βs[end-1] > (βs[end-1] - βs[1]) / 3
    return x_axis(m, βs; lo = βs[1], b = far ? βs[end-1] : βs[end])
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
