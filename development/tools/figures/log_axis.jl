# The limits and ticks of a logarithmic axis, so that every figure has normal numbers or whole powers of ten on it.

using Printf

# A logarithmic axis around the positive values v, with the room low below and high above them (factors): (limits, ticks).
# The ticks are 1, 2, 5 × 10^k, or only powers of ten when the axis spans more than three decades
function log_axis(v; low = 1.6, high = 1.6)
    v = filter(x -> isfinite(x) && x > 0, v)
    isempty(v) && return (0.1, 10.0), ([1.0], ["1"])
    lo, hi = minimum(v) / low, maximum(v) * high
    decades = floor(Int, log10(lo)):ceil(Int, log10(hi))
    if log10(hi / lo) <= 3
        label(m, k) = k >= 0 ? string(m * 10^k) : k >= -4 ? rstrip(@sprintf("%.4f", m * 10.0^k), '0') : m == 1 ? "10^{$k}" : "$(m)·10^{$k}"
        t = [(m * 10.0^k, label(m, k)) for k in decades for m in (1, 2, 5) if lo <= m * 10.0^k <= hi]
        return (lo, hi), (first.(t), last.(t))
    end
    ks = filter(k -> lo <= 10.0^k <= hi, decades)
    ks = ks[1:max(1, ceil(Int, length(ks) / 7)):end]
    return (lo, hi), (10.0 .^ ks, ["10^{$k}" for k in ks])
end
