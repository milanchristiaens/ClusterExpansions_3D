# The core hours of the evolution of a PEPO, for the legends of the figures: the time of every β is in the file D<D_CE>_<pepo>_seconds.csv that make_pepos.jl writes next to the PEPO file.
# We count the cores of the job, also when some of them only give memory, as in the core hours of the contractions. An exact PEPO costs nothing.

# The core hours to get the PEPO at the β of βs, NaN if we do not know the time of all of them
function pepo_core_hours(model, D_CE, pepo, βs)
    pepo == "exact" && return 0.0
    path = joinpath(PEPO_DIR, model, "D$(D_CE)_$(pepo)_seconds.csv")
    isfile(path) || return NaN
    lines = readlines(path)
    columns = Symbol.(split(lines[1], ','))
    rows = [NamedTuple{Tuple(columns)}(Tuple(parse.(Float64, split(l, ',')))) for l in lines[2:end]]
    here = filter(r -> any(β -> isapprox(β, r.beta; atol = 1.0e-9), βs), rows)
    length(here) == length(unique(βs)) || return NaN
    cores(r) = hasproperty(r, :cores) ? r.cores : max(r.threads, 6)
    first_s(r) = hasproperty(r, :first_s) ? r.first_s : 0.0
    cut = sum(cores(r) * r.cut_s for r in here)
    # one evolution for all β
    startswith(pepo, "bp_beta") || return (maximum(cores(r) * r.evolve_s for r in here) + cut) / 3600
    # every β has its own second evolution, on its part of the threads of a job with betas_job β. The first evolution is the same for all β, so it counts once, also when several jobs did it
    part(r) = max(1, r.threads ÷ (hasproperty(r, :betas_job) ? r.betas_job : length(rows))) / r.threads
    return (maximum(cores(r) * first_s(r) for r in here) + sum(cores(r) * part(r) * (r.evolve_s - first_s(r)) for r in here) + cut) / 3600
end

# "3.1 core h (2.4 + 0.7)": the total, the evolution and the contraction
hours_text(x) = x < 0.095 ? string(round(x; digits = 2)) : x < 9.95 ? string(round(x; sigdigits = 2)) : string(round(Int, x))
function cost_label(evolution, contraction)
    evolution == 0 && return "$(hours_text(contraction)) core h"
    isnan(evolution) && return "$(hours_text(contraction)) core h without the evolution"
    return "$(hours_text(evolution + contraction)) core h ($(hours_text(evolution)) + $(hours_text(contraction)))"
end
# the reference in a legend: "QMC: 15 core h (20 β)"
reference_text(ref) = hasproperty(ref, :hours) ? "$(ref.label): $(hours_text(ref.hours)) core h ($(ref.n_β) β)" : ref.label
core_hours(rows) = sum(r.time_s * max(r.cores, 1) for r in rows if isfinite(r.time_s); init = 0.0) / 3600

# The budget (s) of a case without the core hours that the evolution of its PEPO took (at least half of it is left). CE_BUDGET_EVOLUTION = true: the budget of the job counts the evolution
function contraction_budget_s(budget_s, cores, model, D_CE, pepo, βs)
    get(ENV, "CE_BUDGET_EVOLUTION", "false") == "true" || return budget_s
    hours = pepo_core_hours(model, D_CE, pepo, βs)
    isnan(hours) && (@warn "the time of the evolution of $pepo is not known, so the budget does not count it"; return budget_s)
    return max(budget_s / 2, budget_s - hours * 3600 / cores)
end
