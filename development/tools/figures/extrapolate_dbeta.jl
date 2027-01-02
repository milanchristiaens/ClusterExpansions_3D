# The extrapolation of an observable to Δβ = 0, from its values at several time steps. The error of one time step makes an observable O(Δβ) = O(0) + a·Δβ² + b·Δβ³ + ..., so the two smallest Δβ
# give O(0) and a, and with a third Δβ we also know the size of the next term: the difference with the fit that has it is the error bar.

# (O(0), error bar, ratio) from the values ys at the time steps dbs. ratio: the change of O between the two largest of three Δβ divided by that between the two smallest, over what Δβ² gives (1 is perfect).
# NaN for what we do not know: fewer than two Δβ, or an order parameter that is zero (below zero_below) at one Δβ and clearly not (above ordered_from) at another: between their transitions.
function extrapolate_dbeta(dbs, ys; zero_below = 1.0e-3, ordered_from = 0.02)
    keep = sortperm(dbs)
    h, y = dbs[keep], ys[keep]
    x = h .^ 2
    unknown = (; value = NaN, error = NaN, ratio = NaN)
    (length(x) < 2 || any(!isfinite, y) || (minimum(abs, y) < zero_below && maximum(abs, y) > ordered_from)) && return unknown
    line(i, j) = (y[i] * x[j] - y[j] * x[i]) / (x[j] - x[i])
    length(x) == 2 && return (; unknown..., value = line(1, 2))
    # what a term Δβ³ adds to line(i, j), up to the factor b
    left(i, j) = -x[i] * x[j] / (h[i] + h[j])
    with_next_term = (line(1, 2) * left(2, 3) - line(2, 3) * left(1, 2)) / (left(2, 3) - left(1, 2))
    ratio = ((y[3] - y[2]) / (x[3] - x[2])) / ((y[2] - y[1]) / (x[2] - x[1]))
    return (; value = line(1, 2), error = abs(with_next_term - line(1, 2)), ratio)
end
