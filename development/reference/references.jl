# The reference of every model that has one, for all plots: the fit of Talapov and Blöte for the classical Ising model (ising_3d_reference.jl) and the quantum Monte Carlo of tfim_3d_qmc.jl for the
# transverse-field Ising models. model_reference(m) gives nothing for a model without a reference.
include(joinpath(@__DIR__, "ising_3d_reference.jl"))

const TFIM_QMC_CSV = joinpath(@__DIR__, "..", "..", "data", "reference", "tfim3d_qmc.csv")
# m∞ from ⟨m²⟩_L = m∞² + c / L³ (L ≥ QMC_L_MIN, at least three L), only further than QMC_MARGIN above βc; 0 below βc
const QMC_L_MIN = 16
const QMC_MARGIN = 0.005

# QMC rows of g: (L, β) => row, of several rows with the same L and β the last one in the file
function tfim_qmc_rows(g)
    best = Dict{Tuple{Int, Float64}, Dict{Symbol, Float64}}()
    isfile(TFIM_QMC_CSV) || return best
    lines = readlines(TFIM_QMC_CSV)
    names = Symbol.(split(lines[1], ','))
    for l in lines[2:end]
        (isempty(strip(l)) || l == lines[1]) && continue
        r = Dict(k => something(tryparse(Float64, s), NaN) for (k, s) in zip(names, split(l, ',')))
        isapprox(r[:g], g) && (best[(round(Int, r[:L]), r[:beta])] = r)
    end
    return best
end

# (; label, value, second, points): value(β) = the order parameter (nothing where we have no reference), points = the QMC points (nothing for a fit), second = [(β, second observable)]
function model_reference(m)
    if m.kind === :ising && m.g == 0
        return (; label = "Talapov-Blöte", value = talapov_blote_magnetization, second = Tuple{Float64, Float64}[], points = nothing)
    end
    (m.kind === :ising && !is_layered(m)) || return nothing
    qmc = tfim_qmc_rows(m.g)
    isempty(qmc) && return nothing
    points, second = Tuple{Float64, Float64}[], Tuple{Float64, Float64}[]
    for β in sort(unique(last.(keys(qmc))))
        Ls = sort([k[1] for k in keys(qmc) if k[2] == β])
        push!(second, (β, qmc[(last(Ls), β)][:sx]))          # σˣ hardly depends on L
        β < m.beta_c + QMC_MARGIN && continue
        filter!(>=(QMC_L_MIN), Ls)
        length(Ls) >= 3 || continue
        a = ([ones(length(Ls)) [1 / L^3 for L in Ls]] \ [qmc[(L, β)][:m_rms]^2 for L in Ls])[1]
        push!(points, (β, sqrt(max(a, 0.0))))
    end
    value(β) = β < m.beta_c ? 0.0 : (i = findfirst(p -> isapprox(p[1], β; atol = 1.0e-9), points); i === nothing ? nothing : points[i][2])
    return (; label = "QMC", value, second, points)
end

# The line of the reference in a plot between two β: a fine grid for the fit (denser just above βc), otherwise 0 below βc and the QMC points
function reference_line(m, ref, lo, hi)
    if ref.points === nothing
        near = m.beta_c ./ (1 .- 10 .^ range(-9, -2; length = 200))
        βs = sort(unique(vcat(range(lo, hi; length = 400), filter(β -> lo <= β <= hi, near))))
        return βs, ref.value.(βs)
    end
    pts = filter(p -> lo <= p[1] <= hi, ref.points)
    return vcat(lo, m.beta_c, NaN, first.(pts)), vcat(0.0, 0.0, NaN, last.(pts))
end
