# Quantum Monte Carlo reference for the 3D spin-1/2 XXZ model in a field, H = -Jxy Σ (SˣSˣ + SʸSʸ) + Jz Σ SᶻSᶻ - h Σ Sᶻ (simple cubic L×L×L, periodic) at inverse temperature β.
# On the cubic lattice the sign of Jxy can be changed by a sublattice rotation, so this is also the antiferromagnet (Jxy = Jz = 1: Heisenberg).
# We use the stochastic series expansion with directed loops. L·ρs (the spin stiffness) crosses at βc for the XY and Heisenberg
# models, the Binder cumulant of the staggered magnetization along z crosses at βc for the easy-axis model (Jz > Jxy). references.jl makes the order parameter of the plots from m_rms_stag_z = √⟨m²⟩.
# With Jz = h = 0 (bh_b) the order lies in the xy plane. We then rotate the axes, H = -Jxy Σ (SᶻSᶻ + SˣSˣ), so m_z is one of the two components of the order. It is uniform there, and the
# stiffness is not measured (NaN), because this H also has S⁺S⁺ and S⁻S⁻.
# With a field (xy_h1.5) the order also lies in the xy plane, but the axes cannot be rotated. The two ends of a loop under construction are an S⁺ and an S⁻, so from how often they are at the same
# imaginary time we get Σ ⟨S⁺ᵢS⁻ⱼ⟩, and from this m_rms_xy = √⟨m_x² + m_y²⟩ (Dorneich and Troyer, PRE 64, 066701 (2001)). These results have their own file.
# With a small field along the order, - hx Σ Sˣ (the 2δ of the models), H also has the one-site operators hx/2 (S⁺ + S⁻) and a constant hx/2 per site, with the same weight. A line of flipped spins can
# then begin and end at such an operator (string_update!), and m = ⟨Sˣ⟩ is the mean number of S⁺ and S⁻ divided by β hx per site. For the antiferromagnets hx is a staggered field.
using Random, Printf, Statistics

const JXY    = parse(Float64, get(ENV, "QMC_JXY", "1.0"))
const JZ     = parse(Float64, get(ENV, "QMC_JZ", "1.0"))
const HZ     = parse(Float64, get(ENV, "QMC_H", "0.0"))
const HX     = parse(Float64, get(ENV, "QMC_HX", "0.0"))
const LS     = parse.(Int, split(get(ENV, "QMC_LS", "6,8,12"), r"[,_ ]+"; keepempty = false))
const BETAS  = parse.(Float64, split(get(ENV, "QMC_BETAS", "1.02,1.057,1.09"), r"[,_ ]+"; keepempty = false))
const SWEEPS = parse(Int, get(ENV, "QMC_SWEEPS", "20000"))
const THERM  = parse(Int, get(ENV, "QMC_THERM", "2000"))
const SEED   = parse(Int, get(ENV, "QMC_SEED", "1"))
const FIELD = HZ != 0 && HX == 0
const OUT_CSV = get(ENV, "QMC_OUT", joinpath(@__DIR__, "..", "..", "..", "data", "reference", HX > 0 ? "xxz3d_order_field_qmc.csv" : FIELD ? "xxz3d_field_qmc.csv" : "xxz3d_qmc.csv"))
const NBINS  = 20

# The bond operator is C - H_bond ≥ 0 with the field split over the 6 bonds of a site. A vertex is (s1, s2, s1', s2') below and above the operator (spins ±1).
const PLANAR = JZ == 0 && HZ == 0 && HX == 0
const SHIFT = PLANAR ? 0.0 : 0.25 * JXY
diag_energy(s1, s2) = (PLANAR ? -JXY : JZ) * s1 * s2 / 4 - HZ * (s1 + s2) / 12
const CDIAG = maximum(diag_energy(a, b) for a in (-1, 1), b in (-1, 1)) + SHIFT
vertex_index(s1, s2, s3, s4) = 1 + (s1 + 1) ÷ 2 + (s2 + 1) + 2 * (s3 + 1) + 4 * (s4 + 1)
function vertex_weight(s1, s2, s3, s4)
    s1 == s3 && s2 == s4 && return CDIAG - diag_energy(s1, s2)
    PLANAR && s1 == -s3 && s2 == -s4 && return JXY / 4
    s1 == s4 && s2 == s3 && return JXY / 2
    return 0.0
end
const W = [vertex_weight(s1, s2, s3, s4) for s1 in (-1, 1), s2 in (-1, 1), s3 in (-1, 1), s4 in (-1, 1)][:]
flipleg(v, l) = 1 + xor(v - 1, 1 << (l - 1))
# exit probabilities: PEXIT[x, l, v] cumulative over the exit leg x, for a loop that enters vertex v at leg l and flips both legs (x = l: bounce). Of the four exits at most three are possible,
# with weights w1 ≥ w2 ≥ w3 after the flips: the directed-loop equations of Syljuåsen and Sandvik (PRE 66, 046701 (2002)), without a bounce when w1 ≤ w2 + w3
function exit_probabilities(v, l)
    W[v] > 0 || return ones(4)
    w = [x == l ? W[v] : W[flipleg(flipleg(v, l), x)] for x in 1:4]
    i1, i2, i3 = sortperm(w; rev = true)[1:3]
    a = zeros(4, 4)
    e = max(w[i1] - w[i2] - w[i3], 0.0)               # the bounce from the vertex with the largest weight
    a[i1, i1] = e
    a[i1, i2] = a[i2, i1] = (w[i1] - e + w[i2] - w[i3]) / 2
    a[i1, i3] = a[i3, i1] = (w[i1] - e + w[i3] - w[i2]) / 2
    a[i2, i3] = a[i3, i2] = (w[i2] + w[i3] - w[i1] + e) / 2
    return cumsum(a[l, :]) ./ w[l]
end
const PEXIT = [exit_probabilities(v, l)[x] for x in 1:4, l in 1:4, v in 1:16]

mutable struct Sse
    L::Int
    β::Float64
    s::Vector{Int8}
    op::Vector{Int}          # 0: no operator, 2b: diagonal, 2b + 1: off-diagonal on bond b; b = number of bonds + i: the one-site operator of site i
    n::Int
    bonds::Matrix{Int}       # sites of the bonds; bond b points along direction (b - 1) % 3 + 1
end
# the sign of every site in the order parameter
order_signs(L) = [Int8(PLANAR || iseven((i - 1) % L + ((i - 1) ÷ L) % L + (i - 1) ÷ L^2) ? 1 : -1) for i in 1:L^3]
function Sse(L, β)
    site(x, y, z) = 1 + mod(x, L) + L * mod(y, L) + L^2 * mod(z, L)
    bonds = zeros(Int, 2, 3L^3)
    b = 0
    for z in 0:L-1, y in 0:L-1, x in 0:L-1, d in 1:3
        b += 1
        bonds[1, b] = site(x, y, z)
        bonds[2, b] = site(x + (d == 1), y + (d == 2), z + (d == 3))
    end
    # we start from the ordered state with room for all operators, because a random start can freeze into domains deep in the ordered phase
    return Sse(L, β, order_signs(L), zeros(Int, ceil(Int, 1.5 * β * CDIAG * 3L^3) + 20), 0, bonds)
end

function diagonal_update!(c, rng)
    M, bonds = length(c.op), size(c.bonds, 2)
    nb = bonds + (HX > 0 ? length(c.s) : 0)
    weight(b) = b > bonds ? HX / 2 : CDIAG - diag_energy(c.s[c.bonds[1, b]], c.s[c.bonds[2, b]])
    for p in 1:M
        o = c.op[p]
        if o == 0
            b = rand(rng, 1:nb)
            w = weight(b)
            if rand(rng) * (M - c.n) < c.β * nb * w
                c.op[p] = 2b; c.n += 1
            end
        elseif iseven(o)
            w = weight(o ÷ 2)
            if rand(rng) * c.β * nb * w < M - c.n + 1
                c.op[p] = 0; c.n -= 1
            end
        else
            b = o ÷ 2
            if b > bonds
                c.s[b-bonds] *= -1
            else
                c.s[c.bonds[1, b]] *= -1; c.s[c.bonds[2, b]] *= -1
            end
        end
    end
    # room for a third more operators
    c.n * 4 > 3 * M && append!(c.op, zeros(Int, c.n * 4 ÷ 3 + 10 - M))
    return nothing
end

# The levels (states between two operators) of the segment that starts at leg a and ends at leg b: from the operator below it, slot p, to the next one on this site. Returns (p, number of levels)
function segment(a, b, M)
    top = (a - 1) % 4 >= 2                            # a is above its operator: the segment goes up from a to b
    lo, hi = (a - 1) ÷ 4 + 1, (b - 1) ÷ 4 + 1
    top || ((lo, hi) = (hi, lo))
    return lo, mod(hi - lo - 1, M) + 1
end

function exit_leg(rng, l, v)
    u, x = rand(rng), 1
    while u > PEXIT[x, l, v] && x < 4
        x += 1
    end
    return x
end

# lines of flipped spins from one one-site operator to another one: both change between the constant and S⁺ or S⁻. As many lines as there are one-site operators
function string_update!(c, rng, link, vtx)
    bonds = size(c.bonds, 2)
    ends = findall(o -> o ÷ 2 > bonds, c.op)
    for _ in eachindex(ends)
        p, l = rand(rng, ends), rand(rng, (1, 3))
        vtx[p] = flipleg(vtx[p], l)
        leg = link[4(p-1)+l]
        while true
            p, l = (leg - 1) ÷ 4 + 1, (leg - 1) % 4 + 1
            v = vtx[p]
            c.op[p] ÷ 2 > bonds && (vtx[p] = flipleg(v, l); break)
            x = exit_leg(rng, l, v)
            vtx[p] = flipleg(flipleg(v, l), x)
            leg = link[4(p-1)+x]
        end
    end
    return nothing
end

# one sweep of directed loops: nloops loops, returns the total length and (only with a field) the mean number of times that the head of a loop is at the imaginary time of its tail, on another site.
# The tail should be uniform over all sites and levels; we choose a leg, so a loop has the weight 2n × (levels of its segment) / (sites × levels)
function loop_update!(c, rng, nloops, link, vtx, first, last)
    M, bonds = length(c.op), size(c.bonds, 2)
    resize!(link, 4M); resize!(vtx, M); fill!(first, 0); fill!(last, 0)
    HX > 0 && fill!(link, 0)
    s = copy(c.s)
    for p in 1:M
        o = c.op[p]
        o == 0 && continue
        b = o ÷ 2
        # a one-site operator only has the legs 1 (below) and 3 (above)
        i, j = b > bonds ? (b - bonds, 0) : (c.bonds[1, b], c.bonds[2, b])
        a1, a2 = s[i], j == 0 ? -1 : s[j]
        isodd(o) && (s[i] = -a1; j == 0 || (s[j] = -a2))
        vtx[p] = vertex_index(a1, a2, s[i], j == 0 ? -1 : s[j])
        for (k, site) in ((1, i), (2, j))
            site == 0 && continue
            leg = 4(p - 1) + k
            if last[site] == 0
                first[site] = leg
            else
                link[leg] = last[site]; link[last[site]] = leg
            end
            last[site] = leg + 2
        end
    end
    for i in eachindex(first)
        first[i] == 0 && continue
        link[first[i]] = last[i]; link[last[i]] = first[i]
    end
    len, visits = 0, 0.0
    if c.n > 0
        for _ in 1:nloops
            leg0 = 0
            while true
                p = rand(rng, 1:M)
                c.op[p] == 0 && continue
                leg0 = 4(p - 1) + rand(rng, 1:4)
                link[leg0] == 0 || break
            end
            leg = leg0
            lo, levels = FIELD ? segment(leg0, link[leg0], M) : (0, 0)
            tail, crossings = FIELD ? lo + rand(rng, 1:levels) : 0, 0
            while true
                p, l = (leg - 1) ÷ 4 + 1, (leg - 1) % 4 + 1
                v = vtx[p]
                x = c.op[p] ÷ 2 > bonds ? 4 - l : exit_leg(rng, l, v)
                vtx[p] = flipleg(flipleg(v, l), x)
                len += 1
                out = 4(p - 1) + x
                out == leg0 && break
                leg = link[out]
                leg == leg0 && break
                if FIELD
                    lo, k = segment(out, leg, M)
                    crossings += mod(tail - lo - 1, M) < k
                end
            end
            visits += crossings * 2 * c.n * levels / (length(c.s) * M)
        end
    end
    HX > 0 && string_update!(c, rng, link, vtx)
    # back to operators and spins
    for p in 1:M
        c.op[p] == 0 && continue
        v = vtx[p] - 1
        c.op[p] = 2 * (c.op[p] ÷ 2) + ((v & 3) == (v >> 2) ? 0 : 1)
    end
    for i in eachindex(c.s)
        if first[i] == 0
            rand(rng, Bool) && HZ == 0 && (c.s[i] *= -1)
        else
            p, l = (first[i] - 1) ÷ 4 + 1, (first[i] - 1) % 4 + 1
            c.s[i] = ((vtx[p] - 1) >> (l - 1)) & 1 == 1 ? 1 : -1
        end
    end
    return len, visits / nloops
end

# (staggered magnetization averaged over the operators, uniform magnetization, (W_x² + W_y² + W_z²)/3 of the winding numbers)
function measure(c, stag)
    HX > 0 && return count(o -> isodd(o) && o ÷ 2 > size(c.bonds, 2), c.op) / (c.β * HX * length(c.s)), 0.0, 0.0, sum(c.s) / 2length(c.s), 0.0
    s = copy(c.s)
    m, w, acc, k = sum(stag .* s), zeros(Int, 3), 0.0, 0
    ms = 0.0; m2 = 0.0; m4 = 0.0; mu = sum(s) / 2
    for o in c.op
        if isodd(o)
            b = o ÷ 2
            i, j = c.bonds[1, b], c.bonds[2, b]
            w[(b - 1) % 3 + 1] += s[i]
            m -= 2 * (stag[i] * s[i] + stag[j] * s[j])
            s[i] *= -1; s[j] *= -1
        end
        ms += abs(m); m2 += float(m)^2; m4 += float(m)^4; k += 1
    end
    N = length(s)
    return ms / k / 2N, m2 / k / (2.0 * N)^2, m4 / k / (2.0 * N)^4, mu / N, sum(abs2, w ./ c.L) / 3
end

function run_point(L, β, seed)
    rng = Xoshiro(seed)
    c = Sse(L, β)
    stag = Int.(order_signs(L))
    link, vtx, first, last = Int[], Int[], zeros(Int, L^3), zeros(Int, L^3)
    nloops, loops, len = 5, 0, 0
    for k in 1:THERM
        diagonal_update!(c, rng)
        len += loop_update!(c, rng, nloops, link, vtx, first, last)[1]; loops += nloops
        # enough loops to visit about 2n legs per sweep; at most twice as many as before, because the first loops are short
        k % 50 == 0 && (nloops = clamp(round(Int, 2 * c.n * loops / max(len, 1)), 1, 2 * nloops); loops = len = 0)
    end
    r = zeros(6, SWEEPS)
    for k in 1:SWEEPS
        diagonal_update!(c, rng)
        _, visits = loop_update!(c, rng, nloops, link, vtx, first, last)
        r[1:5, k] .= measure(c, stag)
        r[6, k] = (1 + visits) / (2 * L^3)              # m_x² + m_y²; the 1 is the part of i = j
    end
    bl = SWEEPS ÷ NBINS
    err(x) = std([mean(@view x[(b-1)*bl+1:b*bl]) for b in 1:NBINS]) / sqrt(NBINS)
    m2, m4 = mean(r[2, :]), mean(r[3, :])
    # the winding number counts S⁺S⁻ hops, ρs = <W²>/(β L)
    ρL = PLANAR ? fill(NaN, SWEEPS) : r[5, :] ./ β
    return (; ms = mean(r[1, :]), dms = err(r[1, :]), mrms = sqrt(m2), binder = 1 - m4 / (3 * m2^2), mz = mean(r[4, :]), dmz = err(r[4, :]), rhoL = mean(ρL), drhoL = err(ρL),
            mxy = sqrt(mean(r[6, :])), dmxy = err(r[6, :]) / (2 * sqrt(mean(r[6, :]))))
end

function main()
    mkpath(dirname(OUT_CSV))
    header = HX > 0 ? "Jxy,Jz,h,hx,L,beta,sweeps,therm,seed,m,dm,mz,dmz,time_s" :
             FIELD ? "Jxy,Jz,h,L,beta,sweeps,therm,seed,m_rms_xy,dm_rms_xy,mz,dmz,rho_s_L,drho_s_L,time_s" :
             "Jxy,Jz,h,L,beta,sweeps,therm,seed,m_stag_z,dm_stag_z,m_rms_stag_z,binder_stag_z,mz,dmz,rho_s_L,drho_s_L,time_s"
    isfile(OUT_CSV) || open(io -> println(io, header), OUT_CSV, "w")
    points = [(L, β) for L in sort(LS; rev = true) for β in BETAS]
    lk = ReentrantLock()
    Threads.@threads :dynamic for k in eachindex(points)
        L, β = points[k]
        t = @elapsed r = run_point(L, β, SEED + 1000 * k)
        @printf("Jxy %.2f Jz %.2f h %.2f L %3d β %.4f: ρs·L %.4f ± %.4f  staggered |mz| %.5f ± %.5f  U %.4f  mz %.5f ± %.5f  m_xy %.5f ± %.5f  (%.0f s)\n",
                JXY, JZ, HZ, L, β, r.rhoL, r.drhoL, r.ms, r.dms, r.binder, r.mz, r.dmz, FIELD ? r.mxy : NaN, FIELD ? r.dmxy : NaN, t)
        HX > 0 && @printf("    with hx = %g: m %.5f ± %.5f\n", HX, r.ms, r.dms)
        values = HX > 0 ? (r.ms, r.dms, r.mz, r.dmz) : FIELD ? (r.mxy, r.dmxy, r.mz, r.dmz, r.rhoL, r.drhoL) : (r.ms, r.dms, r.mrms, r.binder, r.mz, r.dmz, r.rhoL, r.drhoL)
        flush(stdout)
        lock(lk) do
            open(io -> println(io, join((JXY, JZ, HZ, (HX > 0 ? (HX,) : ())..., L, β, SWEEPS, THERM, SEED, values..., round(t; digits = 1)), ",")), OUT_CSV, "a")
        end
    end
    return nothing
end

main()
