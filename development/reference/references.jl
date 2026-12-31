# The reference of every model that has one, for all plots: the fit of Talapov and Blöte for the classical Ising model (ising/ising_3d_reference.jl) and our quantum Monte Carlo
# for the transverse-field Ising models (tfim/tfim_3d_qmc.jl) and for xxz_d2, heis_af, bh_b and xy_h1.5 (xxz/xxz_3d_qmc.jl). model_reference(m) gives nothing for a model without a reference.
using LinearAlgebra: norm, pinv
include(joinpath(@__DIR__, "ising", "ising_3d_reference.jl"))

const REFERENCE_DATA_DIR = joinpath(@__DIR__, "..", "..", "data", "reference")
# m∞ from ⟨m²⟩_L = m∞² + c / L^p with at least three L ≥ qmc_l_min; 0 below βc
const QMC_L_MIN = 16
# closer to βc than the margin the smallest L grows as the correlation length, |β - βc|^-ν
qmc_l_min(m, s, β) = QMC_L_MIN * max(1.0, (s.margin / (β - m.beta_c))^EXPONENTS[m.class][2])
# For the Ising order of the tfim models and xxz_d2 p = 3. In heis_af, bh_b and xy_h1.5 the order may point in any direction (of space, or of the plane): the spin waves give p = 1, and the script measures
# one of the three or two components, so m² = 3⟨m_z²⟩ or 2⟨m_z²⟩; for xy_h1.5 it measures ⟨m_x² + m_y²⟩ itself.
# These three models have the small field δ, and near βc the order depends a lot on it. So their reference is the QMC with the same field (hx = 2δ), at the largest L: with a field the correlation length is
# finite and there is no 1/L.
function qmc_settings(m)
    if m.kind in (:xxz, :xy, :xy_field) && m.δ > 0
        params = m.kind === :xxz ? (; Jxy = m.Jxy, Jz = m.Jz, h = 0.0) : m.kind === :xy ? (; Jxy = 2 * m.t, Jz = 0.0, h = 0.0) : (; Jxy = m.J, Jz = 0.0, h = m.h)
        return (; file = "xxz3d_order_field_qmc.csv", params = (; params..., hx = 2 * m.δ), column = :m, error = :dm, second = m.kind === :xy_field ? :mz : nothing, second_error = :dmz, components = 1, field = true)
    end
    m.kind === :ising && return (; file = is_layered(m) ? "tfim3d_jz$(m.Jz)_qmc.csv" : "tfim3d_qmc.csv", params = (; g = m.g), column = :m_rms, error = :dm_abs, second = :sx, second_error = :dsx, components = 1, p = 3, margin = 0.005)
    m.kind === :xxz && return (; file = "xxz3d_qmc.csv", params = (; Jxy = m.Jxy, Jz = m.Jz, h = 0.0), column = :m_rms_stag_z, error = :dm_stag_z, second = nothing,
                               components = m.Jz == m.Jxy ? 3 : 1, p = m.Jz == m.Jxy ? 1 : 3, margin = 0.02 * m.beta_c)
    # bh_b as spins: b† = S⁺, so the hopping t is Jxy = 2t
    m.kind === :xy && return (; file = "xxz3d_qmc.csv", params = (; Jxy = 2 * m.t, Jz = 0.0, h = 0.0), column = :m_rms_stag_z, error = :dm_stag_z, second = nothing, components = 2, p = 1, margin = 0.02 * m.beta_c)
    m.kind === :xy_field && return (; file = "xxz3d_field_qmc.csv", params = (; Jxy = m.J, Jz = 0.0, h = m.h), column = :m_rms_xy, error = :dm_rms_xy, second = :mz, second_error = :dmz, components = 1, p = 1, margin = 0.02 * m.beta_c)
    return nothing
end

# QMC rows with these parameters: (L, β) => row, of several rows with the same L and β the last one in the file
function qmc_rows(s)
    best, path = Dict{Tuple{Int, Float64}, Dict{Symbol, Float64}}(), joinpath(REFERENCE_DATA_DIR, s.file)
    isfile(path) || return best
    lines = readlines(path)
    names = Symbol.(split(lines[1], ','))
    for l in lines[2:end]
        (isempty(strip(l)) || l == lines[1]) && continue
        r = Dict(k => something(tryparse(Float64, x), NaN) for (k, x) in zip(names, split(l, ',')))
        all(isapprox(r[k], v) for (k, v) in pairs(s.params)) && (best[(round(Int, r[:L]), r[:beta])] = r)
    end
    return best
end

# error(β) and second_error(β) are the statistical errors of the QMC, NaN where we have none. The one of the order parameter follows from those of ⟨m²⟩_L in the fit against 1 / L^p, and gets larger
# when the points lie further from the fit than their own errors.
# (; label, value, second, points, error, second_error, hours, n_β): value(β) = the order parameter (nothing where we have no reference), points = the QMC points (nothing for a fit), second = [(β, second observable)],
# hours = the core hours of the QMC (every (L, β) runs on one core) and n_β its number of β
function model_reference(m)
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
        s.second === nothing || push!(second, (β, qmc[(last(Ls), β)][s.second]))          # σˣ and Sᶻ hardly depend on L
        s.second === nothing || push!(second_errors, (β, qmc[(last(Ls), β)][s.second_error]))
        if haskey(s, :field)
            r = [qmc[(L, β)] for L in Ls]
            push!(points, (β, r[end][:m]))
            # at least the difference with the L before it
            push!(errors, (β, length(r) > 1 ? max(r[end][:dm], abs(r[end][:m] - r[end-1][:m])) : r[end][:dm]))
            continue
        end
        β > m.beta_c || continue
        filter!(>=(qmc_l_min(m, s, β)), Ls)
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
