# Extrapolation of the vbPEPS order parameter m near βc to infinite bond dimensions, for every model with a scan around βc (submit_scan.sh, KIND=near), with two methods.
# Scaling collapse (Vanhecke e.a., "A scaling hypothesis for projected entangled-pair states"): every set (χpeps, χenv) acts as a finite size with length ℓ,
# m = ℓ^(-β/ν) M(t ℓ^(1/ν)) with t = (β - βc)/βc; ℓ is fitted per set, or ℓ = ξ (the measured correlation length) per point. Transfer matrix (Rams e.a.):
# at every β we extrapolate m linearly in the gap δ of the boundary transfer matrix to δ = 0, and fit m∞(β) = A (β - βc)^β_exp.
# With ξ also step by step: at βc m ~ ξ^(-β/ν), so βc is the β where log m against log ξ is straight, its slope gives β/ν, and the slope of ln m in β at βc grows as ξ^(1/ν).
# ξ is that of the boundary of ⟨ψ|ψ⟩ (used by Vanhecke e.a.) or of ⟨ψ|O|ψ⟩: for the exact fixed point they are the same, so we do every fit with both.
# Only the contraction error goes to zero: βc is that of the PEPO, and for a PEPO that is not exact the difference with the βc of the model is the error of Δβ and D_CE.

ENV["GKSwstype"] = "nul"

using LinearAlgebra, Plots, Printf, Random, Statistics
include(joinpath(@__DIR__, "..", "tools", "figures", "save_figure.jl"))
include(joinpath(@__DIR__, "..", "tools", "runs", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "initial_pepos", "models.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
const FIT_MODELS = split(get(ENV, "CE_MODELS", ""), '+'; keepempty = false)   # empty: every model with a scan
const CASE = "vbpeps_bp"
const GRAD_TOL = 1.0e-5                     # only converged points: the column converged, or ‖∇f‖ at the stop below this
const MIN_CHIPEPS = 3                       # χpeps = 2 is far from scaling
const MIN_POINTS = 4                        # a set needs this many usable β in T_RANGE
const T_RANGE = (-0.0075, 0.0178)           # β/βc - 1 of the points
const T_MAX_CHOICES = (0.0020, 0.0043, 0.0178)   # smaller windows above βc, to see how much βc depends on the choice
const M_MIN = 0.05                          # leave out the points in the tail (m below this)
const K_POLY = 3                            # the inverse scaling function t ℓ^(1/ν) = Σ_{k<K} c_k (m ℓ^(β/ν))^(2k)
const SIGMA_M = 1.0e-3                      # assumed error of one m (scales the reported χ²)
const LENGTHS = (:psipsi => "⟨ψ|ψ⟩", :psiOpsi => "⟨ψ|O|ψ⟩")   # the boundaries whose ξ (and gap δ) we use
# ======================================================================================================================

# The model of the fits: β_exp and ν of its universality class, and βc, the start of the fits and the value where βc is fixed
struct Critical
    bc::Float64
    beta::Float64
    nu::Float64
end
beta_range(c::Critical, tmax = T_RANGE[2]) = (c.bc * (1 + T_RANGE[1]), c.bc * (1 + tmax))

# data[(χpeps, χenv)][β] = m, the converged row with the smallest gradient per (set, β); xis[key][(χpeps, χenv)][β] = (ξ, δ, m) of the rows with a correlation length, key one of LENGTHS
function load_data(m, rows)
    data, xis = Dict{Tuple{Int,Int},Dict{Float64,Float64}}(), Dict(key => Dict{Tuple{Int,Int},Dict{Float64,NTuple{3,Float64}}}() for (key, _) in LENGTHS)
    for r in sort(rows; by = r -> r.eps_last, rev = true)
        (r.timed_out === true || occursin("ERROR", r.check) || occursin("stopped", r.check) || !(r.converged === true || r.eps_last <= GRAD_TOL) || !isfinite(r.obs1)) && continue
        s, o = (r.chi_peps, r.chi_env), order_parameter(m, r.obs1, r.obs2)
        get!(data, s, Dict{Float64,Float64}())[r.beta] = o
        for (key, _) in LENGTHS
            ξ, δ = r[Symbol(:xi_, key)], r[Symbol(:delta_, key)]
            isfinite(ξ) && (get!(xis[key], s, Dict{Float64,NTuple{3,Float64}}())[r.beta] = (ξ, δ, o))
        end
    end
    return data, xis
end
# the sets with enough points for the fits, small to large
usable_sets(data, c) = sort([s for (s, d) in data if s[1] >= MIN_CHIPEPS && count(p -> beta_range(c)[1] <= p[1] <= beta_range(c)[2] && p[2] > M_MIN, d) >= MIN_POINTS]; by = s -> (s[2] * s[1]^2, s))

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
function collapse_fit(crit, data, sets; free = (:bc,), lengths = :fit, xi = nothing, K = K_POLY, βrange = beta_range(crit), mmin = M_MIN, seeds = 6)
    pts = [(i, β, m, lengths === :xi ? xi[s][β][1] : NaN) for (i, s) in enumerate(sets) if haskey(data, s) for (β, m) in sort(collect(data[s]))
           if βrange[1] <= β <= βrange[2] && m > mmin && (lengths === :fit || (haskey(xi, s) && haskey(xi[s], β)))]
    I, βs, ms, ξs = first.(pts), getindex.(pts, 2), getindex.(pts, 3), getindex.(pts, 4)
    nl = lengths === :fit ? length(sets) - 1 : 0
    function unpack(p)
        k = 0
        take() = (k += 1; p[k])
        bc = :bc in free ? take() : crit.bc
        be = :beta in free ? take() : crit.beta
        nu = :nu in free ? take() : crit.nu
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
    :bc in free && push!(p0, crit.bc * (1 - 5e-5))
    :beta in free && push!(p0, crit.beta)
    :nu in free && push!(p0, crit.nu)
    append!(p0, [0.1 * k for k in 1:nl]); append!(p0, [-0.002; 0.1; fill(0.05, K - 2)])
    best = nothing
    for s in 1:seeds
        rng = Xoshiro(s)
        q0 = s == 1 ? copy(p0) : p0 .* (1 .+ 0.2 .* randn(rng, length(p0)))
        :bc in free && (q0[1] = crit.bc * (1 + (s == 1 ? 0.0 : (s <= 3 ? 5e-5 : 2e-3) * randn(rng))))
        fit = try levenberg_marquardt(res, q0) catch; nothing end
        fit === nothing && continue
        (best === nothing || fit[3] < best[3]) && (best = fit)
    end
    p, cov, cost = best
    err = sqrt.(max.(diag(cov), 0))
    return (; crit, q = unpack(p), err, n = length(pts), rms = sqrt(cost / length(pts)) * SIGMA_M, free, lengths)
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
function stepwise_fit(xi; minsets = 4, window = 0.0018)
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
        near = sort([(β, v) for (β, v) in d if abs(β / bc - 1) <= window && v[3] > M_MIN]; by = first)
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
function figure_collapse(title, βc_model, out, data, sets, f, xi, name)
    β_min, β_max = beta_range(f.crit)
    p1 = plot(; xlabel = "β", ylabel = "|m|", legend = :bottomright, legendfontsize = 6, title)
    p2 = plot(; xlabel = "t ℓ^(1/ν)", ylabel = "|m| ℓ^(β/ν)", legend = false, title = @sprintf("Collapse, ℓ %s: βc = %.5f, β = %.3f, ν = %.3f", f.lengths === :xi ? "= ξ" : "per set", f.q.bc, f.q.be, f.q.nu))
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
    vline!(p1, [βc_model]; color = :gray, linestyle = :dot, label = "βc of the model")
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
    println("saved $(save_figure(fig, joinpath(out, "$name.png")))")
end

# The transfer-matrix extrapolation at every β: m = m∞ + a δ over the sets (at least 3), then m∞(β) = A (β - βc)^β_exp for β > βc
function transfer_matrix_fit(crit, xi; minsets = 3)
    βs = sort(unique(β for d in values(xi) for β in keys(d)))
    ext = Tuple{Float64,Float64,Float64}[]
    for β in βs
        pts = [(v[2], v[3]) for (s, d) in xi if s[1] >= MIN_CHIPEPS && haskey(d, β) for v in (d[β],) if isfinite(v[2]) && v[3] > M_MIN]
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
                bc = :bc in free ? p[2] : crit.bc
                be = :beta in free ? p[end] : crit.beta
                return (p[1] .* max.(βe .- bc, 0) .^ be .- me) ./ σe
            end
            p0 = [2.0; (:bc in free ? [crit.bc * (1 - 2.5e-4)] : Float64[]); (:beta in free ? [crit.beta] : Float64[])]
            p, cov, cost = levenberg_marquardt(res, p0)
            push!(fits, (; free, p, err = sqrt.(max.(diag(cov), 0)), chi2 = cost, n = length(βe)))
        end
    end
    return ext, fits
end

is_stable(f) = beta_range(f.crit)[1] < f.q.bc < beta_range(f.crit)[2] && 0.3 < f.q.nu < 2
show_collapse(name, f) = @printf("%-42s n %3d  βc %.6f ± %.0e  β %.4f  ν %.4f  rms(m) %.1e%s\n", name, f.n, f.q.bc, :bc in f.free ? f.err[1] : 0.0, f.q.be, f.q.nu, f.rms,
                                 (f.lengths === :fit ? "  ℓ " * join([@sprintf("%.2f", l) for l in f.q.L], " ") : "") * (is_stable(f) ? "" : "  no stable fit"))

# How much a collapse with ℓ = ξ depends on our choices: the lowest and highest βc, β and ν over K, the window above βc, and leaving out one set
function show_spread(crit, xdata, xsets, xi, free)
    choices = [(xsets, K, tmax) for K in (3, 4) for tmax in T_MAX_CHOICES]
    length(xsets) > 3 && append!(choices, [(filter(!=(s), xsets), K_POLY, T_RANGE[2]) for s in xsets])
    fits = [collapse_fit(crit, xdata, sets; free, lengths = :xi, xi, K, βrange = beta_range(crit, tmax)) for (sets, K, tmax) in choices]
    # a fit needs more points than parameters
    fits = filter(f -> f.n >= length(free) + length(f.q.c) + 3, fits)
    ok = filter(is_stable, fits)
    range_of(get, digits) = join(string.(round.(extrema(get.(ok)); digits)), " – ")
    print("    over $(length(fits)) choices ($(length(ok)) stable)")
    isempty(ok) || print(":", :bc in free ? "  βc $(range_of(f -> f.q.bc, 6))" : "", :beta in free ? "  β $(range_of(f -> f.q.be, 4))" : "", :nu in free ? "  ν $(range_of(f -> f.q.nu, 4))" : "")
    println()
end

function extrapolate(model, D, pepo, rows)
    m = model_settings("$(model)_D$D")
    be, nu = EXPONENTS[m.class]
    crit = Critical(m.beta_c, be, nu)
    data, xis = load_data(m, rows)
    # a PEPO that is not exact has its own βc: we put the window of β around the βc of a first fit
    if !m.exact && length(usable_sets(data, crit)) >= 3
        bc = collapse_fit(crit, data, usable_sets(data, crit)).q.bc
        abs(bc / crit.bc - 1) < 0.03 && (crit = Critical(bc, be, nu))
    end
    sets = usable_sets(data, crit)
    title = "$model, D_CE = $D, $pepo"
    println("\n===== $title: sets (χpeps, χenv) $sets; βc of the model $(m.beta_c), class $(m.class): β = $be, ν = $nu =====")
    length(sets) >= 3 || (println("at least three sets with $MIN_POINTS usable β are needed"); return nothing)
    out = mkpath(model_data_dir("extrapolation", model))
    file(name) = "$(name)_D$(D)_$pepo"
    println("1. Scaling collapse, one length per set")
    bcs = Float64[]
    for K in (3, 4), tmax in T_MAX_CHOICES
        f = collapse_fit(crit, data, sets; K, βrange = beta_range(crit, tmax))
        # a fit needs more points than parameters: βc, K coefficients and the lengths of all sets but one
        f.n < length(sets) + K + 2 && (println("βc free (K $K, β ≤ $(round(beta_range(crit, tmax)[2]; digits = 4))): only $(f.n) points, left out"); continue)
        push!(bcs, f.q.bc)
        show_collapse(@sprintf("βc free (K %d, β ≤ %.4f)", K, beta_range(crit, tmax)[2]), f)
    end
    isempty(bcs) && (println("too few β around βc for a fit: add β with BETAS in submit_scan.sh"); return nothing)
    @printf("βc over these choices: mean %.6f, spread %.6f – %.6f; relative to the βc of the model: %+.2e\n", mean(bcs), minimum(bcs), maximum(bcs), mean(bcs) / m.beta_c - 1)
    length(sets) > 3 && for s in sets
        show_collapse("βc free, without $s", collapse_fit(crit, data, filter(!=(s), sets)))
    end
    figure_collapse(title, m.beta_c, out, data, sets, collapse_fit(crit, data, sets), nothing, file("collapse_length_per_set"))
    # where βc is fixed: the βc of the model for an exact PEPO, otherwise the βc of the collapse
    fixed = m.exact ? crit : Critical(mean(bcs), be, nu)
    show_collapse(@sprintf("βc fixed (%.6f), β free", fixed.bc), collapse_fit(fixed, data, sets; free = (:beta,)))
    show_collapse("βc and β free", collapse_fit(crit, data, sets; free = (:bc, :beta)))
    println("(with one free length per set ν cannot be fitted: ℓ → ℓ^a and ν → a ν give the same collapse)")
    for (key, boundary) in LENGTHS
        extrapolate_xi(crit, fixed, xis[key], sets, key, boundary; title, bc_model = m.beta_c, out, file)
    end
    return nothing
end

# The methods that need ξ, with the ξ (and δ) of one boundary: collapse, step by step and transfer matrix
function extrapolate_xi(crit, fixed, xi, sets, key, boundary; title, bc_model, out, file)
    be, nu = crit.beta, crit.nu
    println("\n----- With ξ of $boundary -----")
    xsets = [s for s in sets if haskey(xi, s)]
    if length(xsets) < 3
        println("2. Fewer than three sets with correlation lengths: run the scan with KIND=near for the collapse with ℓ = ξ and the transfer-matrix method")
        return nothing
    end
    # m of the same runs as ξ
    xdata = Dict(s => Dict(β => v[3] for (β, v) in xi[s]) for s in xsets)
    println("2. Scaling collapse with ℓ = ξ, sets $xsets")
    for free in ((:bc,), (:beta,), (:nu,), (:beta, :nu), (:bc, :beta), (:bc, :nu), (:bc, :beta, :nu))
        c = :bc in free ? crit : fixed
        show_collapse("free $(join(free, ", "))", collapse_fit(c, xdata, xsets; free, lengths = :xi, xi))
        show_spread(c, xdata, xsets, xi, free)
    end
    length(xsets) > 3 && for s in xsets
        show_collapse("free bc, without $s", collapse_fit(crit, xdata, filter(!=(s), xsets); lengths = :xi, xi))
    end
    figure_collapse("$title, ξ of $boundary", bc_model, out, xdata, xsets, collapse_fit(crit, xdata, xsets; lengths = :xi, xi), xi, file("collapse_xi_$key"))
    println("\n3. Step by step with ξ")
    st = stepwise_fit(Dict(s => xi[s] for s in xsets))
    isempty(st.curv) && println("  no β with at least four sets")
    foreach(c -> @printf("  β %.4f: curvature %+.3f, slope %.4f ± %.4f (%d sets)\n", c.β, c.curvature, c.slope, c.dslope, c.n), st.curv)
    @printf("  βc = %.6f, β/ν = %.4f (class %.4f), ν = %.4f, so β = %.4f\n", st.bc, st.ratio, be / nu, st.nu, st.ratio * st.nu)
    length(xsets) > 4 && for s in xsets
        q = stepwise_fit(Dict(u => xi[u] for u in xsets if u != s))
        @printf("  without %s: βc = %.6f, β/ν = %.4f, ν = %.4f\n", s, q.bc, q.ratio, q.nu)
    end
    println("\n4. Transfer-matrix extrapolation: m = m∞ + a δ at every β")
    ext, fits = transfer_matrix_fit(fixed, xi)
    foreach(e -> @printf("  β %.4f: m∞ = %.4f ± %.4f\n", e...), ext)
    for f in fits
        @printf("  m∞ = A (β - βc)^β, free %-10s: %s  (χ² %.1f, %d points)\n", join(f.free, ", "), join([@sprintf("%.6f ± %.0e", p, e) for (p, e) in zip(f.p, f.err)], ", "), f.chi2, f.n)
    end
    open(joinpath(out, file("transfer_matrix_extrapolation_$key") * ".csv"), "w") do io
        println(io, "beta,m_inf,dm_inf")
        foreach(e -> println(io, join(e, ",")), ext)
    end
    return nothing
end

function main()
    for model in (isempty(FIT_MODELS) ? models_with_results("scan_algorithms") : FIT_MODELS)
        rows = filter(r -> r.case == CASE, read_results("scan_algorithms", model))
        for (D, pepo) in sort(unique((r.D_CE, r.pepo) for r in rows))
            try
                extrapolate(model, D, pepo, filter(r -> r.D_CE == D && r.pepo == pepo, rows))
            catch err
                @error "$model, D_CE $D, $pepo: no extrapolation" exception = (err, catch_backtrace())
            end
        end
    end
    return nothing
end

main()
