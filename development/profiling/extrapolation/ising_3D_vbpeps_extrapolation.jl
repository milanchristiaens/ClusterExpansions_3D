# Extrapolation of the vbPEPS magnetization near βc (classical 3D Ising, g = 0, exact PEPO) to infinite bond dimensions, with two methods.
# Scaling collapse (Vanhecke e.a., "A scaling hypothesis for projected entangled-pair states"): every set (χpeps, χenv) acts as a finite size with length ℓ,
# m = ℓ^(-β/ν) M(t ℓ^(1/ν)) with t = (β - βc)/βc; ℓ is fitted per set, or ℓ = ξ (the measured correlation length) per point. Transfer matrix (Rams e.a.):
# at every β we extrapolate m linearly in the gap δ of the boundary transfer matrix to δ = 0, and fit m∞(β) = A (β - βc)^β_exp.
# With ξ also step by step: at βc m ~ ξ^(-β/ν), so βc is the β where log m against log ξ is straight, its slope gives β/ν, and the slope of ln m in β at βc grows as ξ^(1/ν).

ENV["GKSwstype"] = "nul"

using DelimitedFiles, LinearAlgebra, Plots, Printf, Random, Statistics
include(joinpath(@__DIR__, "..", "tools", "save_figure.jl"))   # save_figure: screen and thesis versions (PDF)

# ======================================================================================================================
# Settings
# ======================================================================================================================
const RESULTS = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "profiling", "comparing", get(ENV, "CE_EXTRAP_RESULTS", "hortense_results.csv")))
const XI_RESULTS = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "profiling", "comparing", get(ENV, "CE_EXTRAP_XI", "ising_model_3D_CE_vbpeps_xi.csv")))
const RUN_FILTER = "vbpepsbpc"             # the rows of these runs (the near-βc scan)
const GRAD_TOL = 1.0e-5                     # only converged points: ‖∇f‖ at the stop below this
const SETS = [(3, 9), (3, 12), (3, 15), (4, 11), (4, 14), (4, 16), (4, 18), (3, 18), (4, 24), (5, 20)]   # (χpeps, χenv), small to large; (2, *) is left out: far from scaling
const BETA_RANGE = (0.2200, 0.2256)
const M_MIN = 0.05                          # leave out the points in the tail (m below this)
const K_POLY = 3                            # the inverse scaling function t ℓ^(1/ν) = Σ_{k<K} c_k (m ℓ^(β/ν))^(2k)
const BETA_EXACT, NU_EXACT, BETAC_EXACT = 0.326419, 0.629971, 0.221654626   # 3D Ising (conformal bootstrap) and βc (Monte Carlo); the fits only use them where fixed
const SIGMA_M = 1.0e-3                      # assumed error of one m (scales the reported χ²)
const OUT_DIR = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "profiling", "extrapolation"))
# ======================================================================================================================

# The rows of a csv as named tuples of strings
function read_csv(path)
    isfile(path) || return NamedTuple[]
    raw = readdlm(path, ',', String; quotes = false)
    head = Symbol.(raw[1, :])
    return [NamedTuple{Tuple(head)}(Tuple(raw[i, :])) for i in 2:size(raw, 1) if raw[i, 1] != raw[1, 1]]
end
num(s) = (x = tryparse(Float64, s); x === nothing ? NaN : x)

# data[(χpeps, χenv)][β] = |m|, the converged row with the smallest gradient per (set, β)
function load_magnetization()
    data, grad = Dict{Tuple{Int,Int},Dict{Float64,Float64}}(), Dict{Tuple{Tuple{Int,Int},Float64},Float64}()
    for r in read_csv(RESULTS)
        occursin(RUN_FILTER, r.run) || continue
        (r.timed_out == "true" || occursin("ERROR", r.check) || occursin("stopped", r.check)) && continue
        g, m = num(r.eps_last), num(r.m_re)
        (isfinite(m) && isfinite(g) && g <= GRAD_TOL) || continue
        s, β = (parse(Int, r.chi_peps), parse(Int, r.chi_env)), num(r.beta)
        haskey(grad, (s, β)) && grad[(s, β)] <= g && continue
        grad[(s, β)] = g
        get!(data, s, Dict{Float64,Float64}())[β] = abs(m)
    end
    return data
end

# xi[(χpeps, χenv)][β] = (ξ of ⟨ψ|ψ⟩, δ of ⟨ψ|ψ⟩, |m|)
function load_xi()
    out = Dict{Tuple{Int,Int},Dict{Float64,NTuple{3,Float64}}}()
    for r in read_csv(XI_RESULTS)
        num(r.grad) <= GRAD_TOL || continue
        get!(out, (parse(Int, r.chi_peps), parse(Int, r.chi_env)), Dict{Float64,NTuple{3,Float64}}())[num(r.beta)] = (num(r.xi_psipsi), num(r.delta_psipsi), abs(num(r.m)))
    end
    return out
end

# Levenberg-Marquardt for min ‖res(p)‖² (Jacobian by central differences); returns (p, covariance of p, ‖res‖²)
function levenberg_marquardt(res, p0; maxiter = 400, scale = max.(abs.(p0), 1e-3))
    p, λ = copy(p0), 1e-3
    r = res(p); c = sum(abs2, r)
    jac(p) = reduce(hcat, [(h = 1e-6 * scale[k]; q1 = copy(p); q2 = copy(p); q1[k] += h; q2[k] -= h; (res(q1) - res(q2)) / 2h) for k in eachindex(p)])
    J = jac(p)
    for _ in 1:maxiter
        A, g = J' * J, J' * r
        step = -((A + λ * Diagonal(diag(A) .+ 1e-12)) \ g)
        q = p + step; rq = res(q); cq = sum(abs2, rq)
        if isfinite(cq) && cq < c
            done = (c - cq) < 1e-12 * c
            p, r, c, λ = q, rq, cq, λ / 3
            J = jac(p)
            done && break
        else
            λ *= 4
            λ > 1e10 && break
        end
    end
    dof = max(length(r) - length(p), 1)
    return p, pinv(J' * J) * c / dof, c
end

# The scaling collapse. free ⊆ (:bc, :beta, :nu); lengths = :fit (one ℓ per set, ℓ of the first set = 1) or :xi (ℓ = ξ of the point).
# The residual is the distance along t of the point to the curve, divided by its slope, so that it is an error in m (in units of SIGMA_M).
function collapse_fit(data, sets; free = (:bc,), lengths = :fit, xi = nothing, K = K_POLY, βrange = BETA_RANGE, mmin = M_MIN, seeds = 6)
    pts = [(i, β, m, lengths === :xi ? xi[s][β][1] : NaN) for (i, s) in enumerate(sets) if haskey(data, s) for (β, m) in sort(collect(data[s]))
           if βrange[1] <= β <= βrange[2] && m > mmin && (lengths === :fit || (haskey(xi, s) && haskey(xi[s], β)))]
    I, βs, ms, ξs = first.(pts), getindex.(pts, 2), getindex.(pts, 3), getindex.(pts, 4)
    nl = lengths === :fit ? length(sets) - 1 : 0
    function unpack(p)
        k = 0
        take() = (k += 1; p[k])
        bc = :bc in free ? take() : BETAC_EXACT
        be = :beta in free ? take() : BETA_EXACT
        nu = :nu in free ? take() : NU_EXACT
        L = lengths === :fit ? exp.([0.0; [take() for _ in 1:nl]]) : nothing
        c = [take() for _ in 1:K]
        return (; bc, be, nu, L, c)
    end
    function res(p)
        q = unpack(p)
        ℓ = lengths === :fit ? q.L[I] : ξs
        y = ms .* ℓ .^ (q.be / q.nu)
        G = sum(q.c[k] .* y .^ (2(k - 1)) for k in 1:K)
        dG = sum(2(k - 1) * q.c[k] .* y .^ (2k - 3) for k in 2:K)
        x = (βs .- q.bc) ./ q.bc .* ℓ .^ (1 / q.nu)
        return (x .- G) ./ max.(abs.(dG), 1e-3) ./ ℓ .^ (q.be / q.nu) ./ SIGMA_M
    end
    p0 = Float64[]
    :bc in free && push!(p0, BETAC_EXACT - 1e-5)
    :beta in free && push!(p0, BETA_EXACT)
    :nu in free && push!(p0, NU_EXACT)
    append!(p0, [0.1 * k for k in 1:nl]); append!(p0, [-0.002; 0.1; fill(0.05, K - 2)])
    best = nothing
    for s in 1:seeds
        rng = Xoshiro(s)
        q0 = s == 1 ? copy(p0) : p0 .* (1 .+ 0.2 .* randn(rng, length(p0)))
        :bc in free && (q0[1] = BETAC_EXACT + (s == 1 ? 0.0 : 1e-5 * randn(rng)))
        fit = try levenberg_marquardt(res, q0) catch; nothing end
        fit === nothing && continue
        (best === nothing || fit[3] < best[3]) && (best = fit)
    end
    p, cov, cost = best
    err = sqrt.(max.(diag(cov), 0))
    return (; q = unpack(p), err, n = length(pts), rms = sqrt(cost / length(pts)) * SIGMA_M, free, lengths)
end

# least squares of y with the polynomial of degree n in x: coefficients (constant first) and their errors
function polyfit(x, y, n)
    X = [xi^k for xi in x, k in 0:n]
    c = X \ y
    dof = length(x) - n - 1
    σ2 = dof > 0 ? sum(abs2, X * c - y) / dof : 0.0
    return c, sqrt.(max.(diag(pinv(X' * X)) .* σ2, 0))
end

# The three steps with ξ. 1: at every β the curvature of ln m against ln ξ over the sets (above βc the curve bends up to a constant, below βc down to 0); βc is its zero.
# 2: the slope there is -β/ν. 3: ln m of every set around βc as a parabola in β, and the slope of ln(d ln m / dβ) against ln ξ is 1/ν. (Nothing when there is no zero.)
function stepwise_fit(xi; minsets = 4, window = 4.0e-4)
    βs = sort(unique(β for d in values(xi) for β in keys(d)))
    curv = NamedTuple[]
    for β in βs
        pts = [(log(d[β][1]), log(d[β][3])) for d in values(xi) if haskey(d, β) && d[β][3] > M_MIN]
        length(pts) < minsets && continue
        x0 = mean(first.(pts))
        c, = polyfit(first.(pts) .- x0, last.(pts), 2)
        l, σ = polyfit(first.(pts), last.(pts), 1)
        push!(curv, (; β, curvature = c[3], slope = l[2], dslope = σ[2], n = length(pts)))
    end
    k = findfirst(i -> curv[i].curvature < 0 <= curv[i+1].curvature, 1:length(curv)-1)
    k === nothing && return (; curv, bc = NaN, ratio = NaN, nu = NaN)
    a, b = curv[k], curv[k+1]
    w = -a.curvature / (b.curvature - a.curvature)
    bc, ratio = a.β + w * (b.β - a.β), -(a.slope + w * (b.slope - a.slope))
    pts = Tuple{Float64,Float64}[]
    for d in values(xi)
        near = sort([(β, v) for (β, v) in d if abs(β - bc) <= window && v[3] > M_MIN]; by = first)
        length(near) < 4 && continue
        x = [n[1] - bc for n in near] ./ 1.0e-4
        slope = polyfit(x, [log(n[2][3]) for n in near], 2)[1][2] / 1.0e-4
        ξc = exp(polyfit(x, [log(n[2][1]) for n in near], 2)[1][1])
        slope > 0 && push!(pts, (log(ξc), log(slope)))
    end
    nu = length(pts) >= 3 ? 1 / polyfit(first.(pts), last.(pts), 1)[1][2] : NaN
    return (; curv, bc, ratio, nu)
end

# The figures: m(β) of every set, the collapse with the fit f, and with ξ ln m against ln ξ at every β
function figure_collapse(data, sets, f, xi, name)
    β_min, β_max = BETA_RANGE
    p1 = plot(; xlabel = "β", ylabel = "|m|", legend = :bottomright, legendfontsize = 6, title = "vbPEPS, g = 0")
    p2 = plot(; xlabel = "t ℓ^(1/ν)", ylabel = "|m| ℓ^(β/ν)", legend = false, title = @sprintf("Collapse, ℓ %s: βc = %.6f, β = %.3f, ν = %.3f", f.lengths === :xi ? "= ξ" : "per set", f.q.bc, f.q.be, f.q.nu))
    ymax = 0.0
    for (i, s) in enumerate(sets)
        pts = sort([(β, m) for (β, m) in data[s] if β_min <= β <= β_max]; by = first)
        color = cgrad(:turbo)[0.05 + 0.9 * (i - 1) / max(length(sets) - 1, 1)]
        plot!(p1, first.(pts), last.(pts); color, marker = :circle, markersize = 3, label = "(χenv, χpeps) = ($(s[2]), $(s[1]))")
        used = filter(p -> p[2] > M_MIN && (f.lengths === :fit || haskey(xi[s], p[1])), pts)
        isempty(used) && continue
        ℓ = [f.lengths === :xi ? xi[s][β][1] : f.q.L[i] for (β, _) in used]
        y = last.(used) .* ℓ .^ (f.q.be / f.q.nu)
        scatter!(p2, (first.(used) .- f.q.bc) ./ f.q.bc .* ℓ .^ (1 / f.q.nu), y; color, markersize = 4, label = "")
        ymax = max(ymax, maximum(y))
    end
    ys = range(0, 1.02 * ymax, 200)
    plot!(p2, [sum(f.q.c[k] * y^(2(k - 1)) for k in eachindex(f.q.c)) for y in ys], ys; color = :black, linewidth = 1, label = "")
    vline!(p1, [BETAC_EXACT]; color = :gray, linestyle = :dot, label = "βc (Monte Carlo)")
    p3 = nothing
    if f.lengths === :xi
        p3 = plot(; xlabel = "ξ", ylabel = "|m|", xscale = :log10, yscale = :log10, legend = :outerright, legendfontsize = 6, title = "Straight line at βc")
        βs = [β for β in sort(unique(β for s in sets for β in keys(xi[s]))) if β_min <= β <= β_max]
        for (i, β) in enumerate(βs)
            pts = sort([xi[s][β][[1, 3]] for s in sets if haskey(xi[s], β) && xi[s][β][3] > M_MIN]; by = first)
            length(pts) > 1 && plot!(p3, first.(pts), last.(pts); color = cgrad(:turbo)[0.05 + 0.9 * (i - 1) / max(length(βs) - 1, 1)], marker = :circle, markersize = 3, label = "β = $β")
        end
        all_pts = [xi[s][β][[1, 3]] for s in sets for β in βs if haskey(xi[s], β) && xi[s][β][3] > M_MIN]
        lims(v) = (minimum(v) / 1.05, maximum(v) * 1.05)
        nice(v, l) = (t = filter(x -> l[1] <= x <= l[2], v); (t, string.(t)))
        lx, ly = lims(first.(all_pts)), lims(last.(all_pts))
        plot!(p3; xlims = lx, ylims = ly, xticks = nice([2, 3, 4, 5, 6, 8, 10, 15, 20], lx), yticks = nice([0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5], ly))
    end
    fig = panel_figure([p1, p2, p3]; layout = (1, p3 === nothing ? 2 : 3), size = (p3 === nothing ? 1200 : 1800, 520), left_margin = 8Plots.mm, bottom_margin = 8Plots.mm)
    println("saved $(save_figure(fig, joinpath(OUT_DIR, "$name.png")))")
end

# The transfer-matrix extrapolation at every β: m = m∞ + a δ over the sets (at least 3), then m∞(β) = A (β - βc)^β_exp for β > βc
function transfer_matrix_fit(xi; minsets = 3)
    βs = sort(unique(β for d in values(xi) for β in keys(d)))
    ext = Tuple{Float64,Float64,Float64}[]
    for β in βs
        pts = [(v[2], v[3]) for (s, d) in xi if s[1] >= 3 && haskey(d, β) for v in (d[β],) if isfinite(v[2]) && v[3] > M_MIN]
        length(pts) < minsets && continue
        X = [ones(length(pts)) first.(pts)]
        coef = X \ last.(pts)
        σ = sqrt(sum(abs2, X * coef - last.(pts)) / max(length(pts) - 2, 1)) * sqrt(inv(X' * X)[1, 1])
        push!(ext, (β, coef[1], σ))
    end
    fits = []
    if length(ext) >= 3
        βe, me, σe = first.(ext), getindex.(ext, 2), max.(last.(ext), 1e-4)
        for free in ((:bc,), (:beta,), (:bc, :beta))
            function res(p)
                bc = :bc in free ? p[2] : BETAC_EXACT
                be = :beta in free ? p[end] : BETA_EXACT
                return (p[1] .* max.(βe .- bc, 0) .^ be .- me) ./ σe
            end
            p0 = [2.0; (:bc in free ? [0.2216] : Float64[]); (:beta in free ? [BETA_EXACT] : Float64[])]
            p, cov, cost = levenberg_marquardt(res, p0)
            push!(fits, (; free, p, err = sqrt.(max.(diag(cov), 0)), chi2 = cost, n = length(βe)))
        end
    end
    return ext, fits
end

show_collapse(name, f) = @printf("%-42s n %3d  βc %.6f ± %.0e  β %.4f  ν %.4f  rms(m) %.1e%s\n", name, f.n, f.q.bc, :bc in f.free ? f.err[1] : 0.0, f.q.be, f.q.nu, f.rms,
                                 (f.lengths === :fit ? "  ℓ " * join([@sprintf("%.2f", l) for l in f.q.L], " ") : "") * (BETA_RANGE[1] < f.q.bc < BETA_RANGE[2] && 0.3 < f.q.nu < 2 ? "" : "  no stable fit"))

function main()
    mkpath(OUT_DIR)
    data = load_magnetization()
    sets = [s for s in SETS if haskey(data, s)]
    println("sets with data: ", sets, "\nexact βc = $BETAC_EXACT, β = $BETA_EXACT, ν = $NU_EXACT\n")
    println("1. Scaling collapse, one length per set")
    bcs = Float64[]
    for K in (3, 4), βmax in (0.2221, 0.2226, 0.2256)
        f = collapse_fit(data, sets; K, βrange = (BETA_RANGE[1], βmax))
        push!(bcs, f.q.bc)
        show_collapse("βc free (K $K, β ≤ $βmax)", f)
    end
    @printf("βc over these choices: mean %.6f, spread %.6f – %.6f\n", mean(bcs), minimum(bcs), maximum(bcs))
    for s in sets
        show_collapse("βc free, without $s", collapse_fit(data, filter(!=(s), sets)))
    end
    figure_collapse(data, sets, collapse_fit(data, sets), nothing, "collapse_length_per_set")
    show_collapse("βc fixed, β free", collapse_fit(data, sets; free = (:beta,)))
    show_collapse("βc and β free", collapse_fit(data, sets; free = (:bc, :beta)))
    println("(with one free length per set ν cannot be fitted: ℓ → ℓ^a and ν → a ν give the same collapse)")
    xi = load_xi()
    if isempty(xi)
        println("\n2. No correlation lengths ($XI_RESULTS): run the scan with CE_COMPARE_XI = true for the collapse with ℓ = ξ and the transfer-matrix method")
        return nothing
    end
    # m of the same runs as ξ
    xsets = [s for s in SETS if haskey(xi, s)]
    xdata = Dict(s => Dict(β => v[3] for (β, v) in xi[s]) for s in xsets)
    println("\n2. Scaling collapse with ℓ = ξ (the correlation length of the boundary of ⟨ψ|ψ⟩), sets $xsets")
    for free in ((:bc,), (:beta,), (:nu,), (:beta, :nu), (:bc, :beta), (:bc, :nu), (:bc, :beta, :nu))
        show_collapse("free $(join(free, ", "))", collapse_fit(xdata, xsets; free, lengths = :xi, xi))
    end
    for s in xsets
        length(xsets) > 3 && show_collapse("free bc, without $s", collapse_fit(xdata, filter(!=(s), xsets); lengths = :xi, xi))
    end
    figure_collapse(xdata, xsets, collapse_fit(xdata, xsets; lengths = :xi, xi), xi, "collapse_xi")
    println("\n3. Step by step with ξ")
    st = stepwise_fit(Dict(s => xi[s] for s in xsets))
    isempty(st.curv) && println("  no β with at least four sets")
    foreach(c -> @printf("  β %.4f: curvature %+.3f, slope %.4f ± %.4f (%d sets)\n", c.β, c.curvature, c.slope, c.dslope, c.n), st.curv)
    @printf("  βc = %.6f, β/ν = %.4f (exact %.4f), ν = %.4f, so β = %.4f\n", st.bc, st.ratio, BETA_EXACT / NU_EXACT, st.nu, st.ratio * st.nu)
    for s in xsets
        length(xsets) > 4 || break
        q = stepwise_fit(Dict(u => xi[u] for u in xsets if u != s))
        @printf("  without %s: βc = %.6f, β/ν = %.4f, ν = %.4f\n", s, q.bc, q.ratio, q.nu)
    end
    println("\n4. Transfer-matrix extrapolation: m = m∞ + a δ at every β")
    ext, fits = transfer_matrix_fit(xi)
    for (β, m, σ) in ext
        @printf("  β %.4f: m∞ = %.4f ± %.4f\n", β, m, σ)
    end
    for f in fits
        @printf("  m∞ = A (β - βc)^β, free %-10s: %s  (χ² %.1f, %d points)\n", join(f.free, ", "), join([@sprintf("%.6f ± %.0e", p, e) for (p, e) in zip(f.p, f.err)], ", "), f.chi2, f.n)
    end
    open(joinpath(OUT_DIR, "transfer_matrix_extrapolation.csv"), "w") do io
        println(io, "beta,m_inf,dm_inf")
        foreach(e -> println(io, join(e, ",")), ext)
    end
    return nothing
end

main()
