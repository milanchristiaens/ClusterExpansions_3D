# The reference of every model that has one, for all plots: the fit of Talapov and Blöte for the classical Ising model (classical_ising/classical_ising_3d_literature.jl) and our quantum Monte Carlo
# for the transverse-field Ising models (tfim/tfim_3d_qmc.jl) and for xxz_d2, heis_af, bh_b and xy_h1.5 (xxz/xxz_3d_qmc.jl). model_reference(m) gives nothing for a model without a reference.
using LinearAlgebra: norm, pinv
include(joinpath(@__DIR__, "classical_ising", "classical_ising_3d_literature.jl"))

const REFERENCE_DATA_DIR = joinpath(@__DIR__, "..", "..", "data", "reference")
# We only use the L ≥ qmc_l_min: close to βc (the relative distance below QMC_T_MIN) the smallest L grows as the correlation length, |β - βc|^-ν
const QMC_L_MIN = 24
const QMC_T_MIN = 0.058
qmc_l_min(m, β) = QMC_L_MIN * max(1.0, (QMC_T_MIN / abs(β / m.beta_c - 1))^EXPONENTS[m.class][2])
# With the field δ: what we add to the error for a larger L, as a part of the difference between the two largest L (from L = 32 to 48 to 64 the differences get about six times smaller)
const QMC_FIELD_STEP = 0.2
# The Ising order of the tfim models and xxz_d2: the weighted mean of ⟨|m|⟩ over these L, which no longer depends on L when L is much larger than the correlation length. 0 below βc.
# In heis_af, bh_b and xy_h1.5 the order may point in any direction (of space, or of the plane). Then the spin waves give ⟨m²⟩_L = m∞² + c / L^p with p = 1, a fit with at least three L, and the script measures
# one of the three or two components, so m² = 3⟨m_z²⟩ or 2⟨m_z²⟩; for xy_h1.5 it measures ⟨m_x² + m_y²⟩ itself.
# These three models have the small field δ, and near βc the order depends a lot on it. So their reference is the QMC with the same field (hx = 2δ), at the largest L: with a field the correlation length is
# finite and there is no 1/L.
function qmc_settings(m)
    if m.kind in (:xxz, :xy, :xy_field) && m.δ > 0
        params = m.kind === :xxz ? (; Jxy = m.Jxy, Jz = m.Jz, h = 0.0) : m.kind === :xy ? (; Jxy = 2 * m.t, Jz = 0.0, h = 0.0) : (; Jxy = m.J, Jz = 0.0, h = m.h)
        return (; file = "xxz3d_order_field_qmc.csv", params = (; params..., hx = 2 * m.δ), column = :m, error = :dm, second = m.kind === :xy_field ? :mz : nothing, second_error = :dmz, components = 1, field = true)
    end
    m.kind === :ising && return (; file = is_layered(m) ? "tfim3d_jz$(m.Jz)_qmc.csv" : "tfim3d_qmc.csv", params = (; g = m.g), column = :m_abs, error = :dm_abs, second = :sx, second_error = :dsx)
    m.kind === :xxz && m.Jz != m.Jxy && return (; file = "xxz3d_qmc.csv", params = (; Jxy = m.Jxy, Jz = m.Jz, h = 0.0), column = :m_stag_z, error = :dm_stag_z, second = nothing)
    m.kind === :xxz && return (; file = "xxz3d_qmc.csv", params = (; Jxy = m.Jxy, Jz = m.Jz, h = 0.0), column = :m_rms_stag_z, error = :dm_stag_z, second = nothing, components = 3, p = 1)
    # bh_b as spins: b† = S⁺, so the hopping t is Jxy = 2t
    m.kind === :xy && return (; file = "xxz3d_qmc.csv", params = (; Jxy = 2 * m.t, Jz = 0.0, h = 0.0), column = :m_rms_stag_z, error = :dm_stag_z, second = nothing, components = 2, p = 1)
    m.kind === :xy_field && return (; file = "xxz3d_field_qmc.csv", params = (; Jxy = m.J, Jz = 0.0, h = m.h), column = :m_rms_xy, error = :dm_rms_xy, second = :mz, second_error = :dmz, components = 1, p = 1)
    return nothing
end

# QMC rows with these parameters: (L, β) => row. Of several rows with the same L, β and seed we take the last one in the file, and we average over the seeds
function qmc_rows(s)
    rows, path = Dict{Tuple{Int, Float64}, Dict{Float64, Dict{Symbol, Float64}}}(), joinpath(REFERENCE_DATA_DIR, s.file)
    isfile(path) || return Dict{Tuple{Int, Float64}, Dict{Symbol, Float64}}()
    lines = readlines(path)
    names = Symbol.(split(lines[1], ','))
    for l in lines[2:end]
        fields = split(l, ',')
        length(fields) == length(names) || continue      # an empty line, or one that two jobs wrote at the same time
        r = Dict(k => something(tryparse(Float64, x), NaN) for (k, x) in zip(names, fields))
        all(isapprox(r[k], v) for (k, v) in pairs(s.params)) && (get!(Dict{Float64, Dict{Symbol, Float64}}, rows, (round(Int, r[:L]), r[:beta]))[r[:seed]] = r)
    end
    return Dict(k => average_seeds(s, collect(values(r))) for (k, r) in rows)
end
function average_seeds(s, rows)
    w = [r[:sweeps] for r in rows] ./ sum(r[:sweeps] for r in rows)
    average(k) = sum(w .* [r[k] for r in rows])
    average_error(k) = norm(w .* [r[k] for r in rows])
    avg = Dict(s.column => average(s.column), s.error => average_error(s.error), :time_s => sum(r[:time_s] for r in rows))
    s.second === nothing || merge!(avg, Dict(s.second => average(s.second), s.second_error => average_error(s.second_error)))
    return avg
end
# The weighted mean of x with the errors dx, and its error, which gets larger when the values lie further apart than their own errors
function weighted_mean(x, dx)
    w = 1 ./ dx .^ 2
    avg = sum(w .* x) / sum(w)
    misfit = length(x) > 1 ? sqrt(sum(w .* (x .- avg) .^ 2) / (length(x) - 1)) : 1.0
    return avg, max(1.0, misfit) / sqrt(sum(w))
end

# error(β) and second_error(β) are the statistical errors of the QMC, NaN where we have none. The one of the order parameter is that of the weighted mean (or of the fit against 1 / L^p),
# and gets larger when the points lie further apart (or further from the fit) than their own errors.
# (; label, value, second, points, error, second_error, hours, n_β): value(β) = the order parameter (nothing where we have no reference), points = the QMC points (nothing for a fit), second = [(β, second observable)],
# hours = the core hours of the QMC (every (L, β) runs on one core) and n_β its number of β
function model_reference(m)
    is_triangular(m) && return triangular_reference(m)
    if m.kind === :ising && m.g == 0
        return (; label = "Talapov-Blöte", value = talapov_blote_magnetization, second = Tuple{Float64, Float64}[], points = nothing, error = β -> NaN, second_error = β -> NaN)
    end
    s = qmc_settings(m)
    s === nothing && return nothing
    qmc = qmc_rows(s)
    isempty(qmc) && return nothing
    points, second = Tuple{Float64, Float64}[], Tuple{Float64, Float64}[]
    errors, second_errors = Tuple{Float64, Float64}[], Tuple{Float64, Float64}[]
    for β in sort(unique(last.(keys(qmc))))
        Ls = sort([k[1] for k in keys(qmc) if k[2] == β])
        large = filter(>=(qmc_l_min(m, β)), Ls)
        if s.second !== nothing
            # σˣ and Sᶻ hardly depend on L
            x, dx = weighted_mean(([qmc[(L, β)][k] for L in (haskey(s, :field) || isempty(large) ? Ls[end:end] : large)] for k in (s.second, s.second_error))...)
            push!(second, (β, x))
            push!(second_errors, (β, dx))
        end
        if haskey(s, :field)
            r = [qmc[(L, β)] for L in Ls]
            push!(points, (β, r[end][s.column]))
            push!(errors, (β, length(r) > 1 ? hypot(r[end][s.error], QMC_FIELD_STEP * (r[end][s.column] - r[end-1][s.column])) : r[end][s.error]))
            continue
        end
        β > m.beta_c || continue
        Ls = large
        if !haskey(s, :p)
            isempty(Ls) && continue
            x, dx = weighted_mean(([qmc[(L, β)][k] for L in Ls] for k in (s.column, s.error))...)
            push!(points, (β, x))
            push!(errors, (β, dx))
            continue
        end
        length(Ls) >= 3 || continue
        X = [ones(length(Ls)) [1 / L^s.p for L in Ls]]
        m2 = [s.components * qmc[(L, β)][s.column]^2 for L in Ls]
        fit = X \ m2
        a = fit[1]
        push!(points, (β, sqrt(max(a, 0.0))))
        δ = [2 * s.components * qmc[(L, β)][s.column] * qmc[(L, β)][s.error] for L in Ls]
        misfit = sqrt(sum(abs2, (m2 - X * fit) ./ δ) / (length(Ls) - 2))
        push!(errors, (β, a > 0 ? max(1.0, misfit) * norm(pinv(X)[1, :] .* δ) / (2 * sqrt(a)) : NaN))
    end
    value(β) = β < m.beta_c && !haskey(s, :field) ? 0.0 : (i = findfirst(p -> isapprox(p[1], β; atol = 1.0e-9), points); i === nothing ? nothing : points[i][2])
    at(list, β) = (i = findfirst(p -> isapprox(p[1], β; atol = 1.0e-9), list); i === nothing ? NaN : list[i][2])
    return (; label = "QMC", value, second, points, error = β -> at(errors, β), second_error = β -> at(second_errors, β), field = haskey(s, :field),
            hours = sum(r[:time_s] for r in values(qmc)) / 3600, n_β = length(unique(last.(keys(qmc)))))
end

# The order parameter between and below the QMC points, down to βc: m = t^β (a + b t^θ + c t) with t = 1 - βc/β, the form of Talapov and Blöte, with the known exponents of the 3D Ising class
# (θ = ων, ω = 0.82968 from the conformal bootstrap). a, b, c and βc are fitted to the QMC points with t <= FIT_T_MAX.
# (; value, limits, beta_c, beta_c_error): limits(β) = the smallest and largest m over the βc within one standard error. nothing without enough points
const FIT_T_MAX = 0.32
const FIT_THETA = 0.82968 * EXPONENTS[:ising][2]
function critical_fit(m, ref)
    (ref !== nothing && m.class === :ising && ref.points !== nothing) || return nothing
    pts = filter(p -> 1 - m.beta_c / p[1] <= FIT_T_MAX && isfinite(ref.error(p[1])), ref.points)
    length(pts) >= 4 || return nothing
    βs, x, dx = first.(pts), last.(pts), ref.error.(first.(pts))
    powers = EXPONENTS[:ising][1] .+ (0.0, FIT_THETA, 1.0)
    basis(βc, β) = (t = max(1 - βc / β, 0.0); [t^p for p in powers])
    function fit(βc)
        X = reduce(vcat, [basis(βc, β)' for β in βs]) ./ dx
        c = X \ (x ./ dx)
        return (; βc, c, χ2 = sum(abs2, X * c - x ./ dx))
    end
    fits = fit.(range(0.995 * m.beta_c, min(1.005 * m.beta_c, minimum(βs) * (1 - 1.0e-5)); length = 2001))
    best = argmin(f -> f.χ2, fits)
    # the standard error gets larger when the points lie further from the fit than their own errors
    kept = filter(f -> f.χ2 <= best.χ2 + max(1.0, best.χ2 / max(length(pts) - 4, 1)), fits)
    at(f, β) = sum(f.c .* basis(f.βc, β))
    return (; value = β -> at(best, β), limits = β -> extrema(at(f, β) for f in kept), beta_c = best.βc, beta_c_error = (last(kept).βc - first(kept).βc) / 2)
end

# ising_tri: the Monte Carlo of classical_ising_3d_mc.jl with the diagonal bond, ⟨|m|⟩ of the largest L at every β (0 below βc)
function triangular_reference(m)
    path = joinpath(REFERENCE_DATA_DIR, "ising3d_jd$(m.Jd)_mc.csv")
    isfile(path) || return nothing
    mc = read_mc_csv(path)
    largest = [argmax(i -> (mc.L[i], i), findall(==(β), mc.beta)) for β in sort(unique(mc.beta)) if β > m.beta_c]
    points = [(mc.beta[i], mc.abs_m[i]) for i in largest]
    at(list, β) = (i = findfirst(j -> isapprox(mc.beta[j], β; atol = 1.0e-9), largest); i === nothing ? nothing : list[largest[i]])
    return (; label = "Monte Carlo", value = β -> β < m.beta_c ? 0.0 : at(mc.abs_m, β), second = Tuple{Float64, Float64}[], points,
            error = β -> something(at(mc.abs_m_err, β), NaN), second_error = β -> NaN, field = false)
end

# The line of the reference in a plot between two β: a fine grid for the fit (denser just above βc), otherwise 0 below βc (without a field) and the QMC points
function reference_line(m, ref, lo, hi)
    if ref.points === nothing
        near = m.beta_c ./ (1 .- 10 .^ range(-9, -2; length = 200))
        βs = sort(unique(vcat(range(lo, hi; length = 400), filter(β -> lo <= β <= hi, near))))
        return βs, ref.value.(βs)
    end
    pts = filter(p -> lo <= p[1] <= hi, ref.points)
    ref.field && return first.(pts), last.(pts)
    return vcat(lo, m.beta_c, NaN, first.(pts)), vcat(0.0, 0.0, NaN, last.(pts))
end
