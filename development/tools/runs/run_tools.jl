# Helpers of the run scripts, the checks and the plots: the settings that a job passes, the log, the results files and the time limit of an observation.
# Every (task, model) has one results file, data/<task>/<model>/results.csv, with one row per algorithm, bond dimensions and β; the task is comparing_algorithms, scan_algorithms,
# checks/imaginary_time_evolution, or checks/<kind>/<name of the check> with the kind ctmrg or vbpeps.
# On the laptop the runs write to results_laptop.csv, so that a copy of the Hortense file does not overwrite them; the plots read both.

import Logging
import FileWatching

# Log lines that reach the job log at once: Julia buffers stderr and stdout when they are a file, so the log of a job that is killed would be lost.
# This logger passes every message on to the logger we had and then flushes both streams.
struct FlushingLogger <: Logging.AbstractLogger
    inner::Logging.AbstractLogger
end
Logging.min_enabled_level(l::FlushingLogger) = Logging.min_enabled_level(l.inner)
Logging.shouldlog(l::FlushingLogger, args...) = Logging.shouldlog(l.inner, args...)
Logging.catch_exceptions(l::FlushingLogger) = Logging.catch_exceptions(l.inner)
function Logging.handle_message(l::FlushingLogger, args...; kwargs...)
    Logging.handle_message(l.inner, args...; kwargs...)
    flush(stdout)
    flush(stderr)
    return nothing
end
Logging.global_logger() isa FlushingLogger || Logging.global_logger(FlushingLogger(Logging.global_logger()))

# Memory of this Julia process: on Hortense Julia sees the whole node, so its garbage collector lets garbage grow far past the job limit.
# The job scripts therefore pass --heap-size-hint, the run scripts call GC.gc() after every observation, and we log the memory.
gib_str(x) = string(round(x / 2^30; digits = 2))
memory_note() = "peak RSS $(gib_str(Sys.maxrss())) GiB, live $(gib_str(Base.gc_live_bytes())) GiB"

# ======================================================================================================================
# Settings of a job (development/hpc/); on the laptop none is set
# ======================================================================================================================
# The value of the environment variable name, read with parse_one, or default if it is not set
env_override(name, parse_one, default) = haskey(ENV, name) ? parse_one(ENV[name]) : default
# A list of β: separated by _ (qsub -v splits at commas), also , ; or spaces; sorted
parse_betas(s) = sort(parse.(Float64, split(s, r"[_,; ]+"; keepempty = false)))
# CE_DIMS = "chienv_chipeps", for example 17_5 (D_CE belongs to the model, for example tfim_g4.5_D3)
function job_dims(default)
    haskey(ENV, "CE_DIMS") || return default
    d = Tuple(parse.(Int, split(ENV["CE_DIMS"], '_')))
    length(d) == 2 || error("CE_DIMS = $(ENV["CE_DIMS"]): expected chienv_chipeps, for example 17_5")
    return d
end
# CE_CASES = names separated by +
function job_cases(default, all_cases)
    cases = env_override("CE_CASES", s -> String.(split(s, '+')), default)
    all(in(all_cases), cases) || error("CE_CASES = $(join(cases, "+")): the cases are $(join(all_cases, ", "))")
    return cases
end
const ON_HORTENSE = haskey(ENV, "CE_RESULTS_NAME")                # set by hortense_env.sh
const RESULTS_NAME = get(ENV, "CE_RESULTS_NAME", "results_laptop.csv")
const TASK = get(ENV, "CE_TASK", "comparing_algorithms")          # the task of the run scripts: comparing_algorithms or scan_algorithms

# ======================================================================================================================
# The folders and the results files
# ======================================================================================================================
const DATA_DIR = normpath(joinpath(@__DIR__, "..", "..", "..", "data"))
model_data_dir(task, model) = joinpath(DATA_DIR, split(task, '/')..., model)
# the folder of one run (settings.txt, the timing of every case): CE_RUN, so that the parallel jobs of one run share it, or the date and time
run_dir(task, model) = mkpath(joinpath(model_data_dir(task, model), get(ENV, "CE_RUN", Libc.strftime("%Y%m%d_%H%M", time()))))

# algorithm: BP, CTMRG3D or vbPEPS; run: the run folder; case: the variant of the algorithm; pepo: which PEPO (pepo_name of models.jl)
# obs1, obs2: the two observables of the model (obs1_name, obs2_name); f: the free energy per site (vbPEPS)
# iterations: CTMRG3D iterations or cost-function calls; eps_last: the last change of the corner spectrum or the gradient norm; allowed_s, budget_s: time limits of the observation and the case
# time_s: the whole observation; time_ctmrg_s, time_contract_s: the iterations and the contraction of the observables (CTMRG3D)
# xi_*, delta_*, lambda_*: correlation length, gap and spectrum of the boundary transfer matrix of ⟨ψ|ψ⟩ and ⟨ψ|O|ψ⟩ (vbPEPS with CE_XI = true)
const RESULTS_COLUMNS = (:algorithm, :run, :case, :pepo, :D_CE, :chi_peps, :chi_env, :beta, :obs1_name, :obs1, :obs2_name, :obs2, :f, :iterations, :converged, :eps_last, :timed_out,
                         :allowed_s, :budget_s, :time_s, :time_ctmrg_s, :time_contract_s, :cores, :xi_psipsi, :delta_psipsi, :xi_psiOpsi, :delta_psiOpsi, :lambda_psipsi, :lambda_psiOpsi, :check)
const RESULTS_HEADER = join(RESULTS_COLUMNS, ",")

# Jobs that run at the same time write to the same results file, so every write goes through a lock file next to it (path.lock). The holder refreshes the lock every 30 s;
# a lock that was not refreshed for 5 minutes (of a job that died while writing) is taken over.
with_results_lock(f, path) = FileWatching.Pidfile.mkpidlock(f, path * ".lock"; stale_age = 60, poll_interval = 0.2)

csv_field(x) = x === missing || (x isa AbstractFloat && isnan(x)) ? "" : x isa AbstractFloat ? string(round(x; sigdigits = 12)) :
               x isa AbstractVector ? join(string.(round.(abs.(x); sigdigits = 10)), ";") : replace(string(x), ',' => ' ', '\n' => ' ', '\r' => ' ')

# One line of a results file; columns that are not given stay empty
function results_line(; row...)
    unknown = setdiff(keys(row), RESULTS_COLUMNS)
    isempty(unknown) || error("results_line: unknown columns $unknown")
    return join((csv_field(get(row, c, missing)) for c in RESULTS_COLUMNS), ",")
end
# Appends one row
function append_result(task, model; row...)
    path = joinpath(model_data_dir(task, model), RESULTS_NAME)
    mkpath(dirname(path))
    line = results_line(; row...)
    with_results_lock(path) do
        (isfile(path) && filesize(path) > 0) || write(path, RESULTS_HEADER * "\n")
        open(io -> println(io, line), path, "a")
    end
    return nothing
end

# The checks keep only the newest result: of the lines with the same values in the columns `key` only those of the newest run stay (column run, the date and time).
# A line of the same run replaces the old one.
function put_rows(path, header, lines; key)
    names = split(header, ',')
    at, run = [findfirst(==(k), names) for k in key], findfirst(==("run"), names)
    value(x) = something(tryparse(Float64, x), x)
    id(line) = (p = split(line, ','); (Tuple(value(p[i]) for i in at), p[run]))
    mkpath(dirname(path))
    with_results_lock(path) do
        there = isfile(path) ? readlines(path) : String[]
        isempty(there) || there[1] == header || error("$path has another header")
        old, new = [(id(l)..., l) for l in there[2:end]], [(id(l)..., l) for l in lines]
        newest_old, newest_new = Dict{Any, String}(), Dict{Any, String}()
        foreach(((k, r, _),) -> newest_old[k] = max(get(newest_old, k, ""), r), old)
        foreach(((k, r, _),) -> newest_new[k] = max(get(newest_new, k, ""), r), new)
        kept = [[l for (k, r, l) in old if r > get(newest_new, k, "")]; [l for (k, r, l) in new if r == newest_new[k] && r >= get(newest_old, k, "")]]
        # first a temporary file and then the new name, so that nobody reads half a file
        write(path * ".tmp", join([header; kept], "\n") * "\n")
        mv(path * ".tmp", path; force = true)
    end
    return nothing
end

# The cube-symmetric octants: we only read the runs from this name on, the ones before it have a wrong sign where two edges meet
const OCTANT_FROM_RUN = "20270102_1030"
const CUBE_OCTANTS = ("octant", "octantleadweighted", "octantsigmaweighted", "octantunweighted")
# (a check may add the version of the PEPO to the case: octantleadweighted_complex)
outdated(r) = any(c -> r.case == c || startswith(r.case, c * "_"), CUBE_OCTANTS) && r.run < OCTANT_FROM_RUN

# All rows of (task, model), from results.csv and results_laptop.csv: numbers as Float64 (empty: NaN), D_CE, chi_peps, chi_env, iterations and cores as Int
function read_results(task, model)
    num(s) = something(tryparse(Float64, s), NaN)
    int(s) = something(tryparse(Int, s), 0)
    bool(s) = s == "true" ? true : s == "false" ? false : missing
    ints, bools = (:D_CE, :chi_peps, :chi_env, :iterations, :cores), (:converged, :timed_out)
    texts = (:algorithm, :run, :case, :pepo, :obs1_name, :obs2_name, :lambda_psipsi, :lambda_psiOpsi, :check)
    rows = NamedTuple[]
    for name in ("results.csv", "results_laptop.csv")
        path = joinpath(model_data_dir(task, model), name)
        isfile(path) || continue
        for (i, line) in enumerate(eachline(path))
            line == RESULTS_HEADER && continue
            i == 1 && error("$path has another header than RESULTS_HEADER")
            p = split(line, ','; limit = length(RESULTS_COLUMNS))
            length(p) == length(RESULTS_COLUMNS) || continue
            r = NamedTuple{RESULTS_COLUMNS}(Tuple(c in texts ? String(s) : c in ints ? int(s) : c in bools ? bool(s) : num(s) for (c, s) in zip(RESULTS_COLUMNS, p)))
            outdated(r) || push!(rows, r)
        end
    end
    return rows
end
# the models with results of a task
function models_with_results(task)
    dir = joinpath(DATA_DIR, split(task, '/')...)
    isdir(dir) || return String[]
    return filter(m -> any(f -> isfile(joinpath(dir, m, f)), ("results.csv", "results_laptop.csv")), sort(readdir(dir)))
end

# Of the rows with the same key(r) the one of the newest run (run names start with the date and time)
function newest_rows(key, rows)
    best = Dict{Any, Any}()
    for r in rows
        k = key(r)
        (!haskey(best, k) || r.run >= best[k].run) && (best[k] = r)
    end
    return collect(values(best))
end

# The RAM budget (GiB) of the contraction of the observables on this number of cores: two thirds of the memory of a Hortense job (1.86 GiB per core), because the other tensors and Julia need the rest.
# 4 cores: 5 GiB, 5 cores: 6, 16 cores: 20, 64 cores: 80.
job_ram_gib(cores) = round(Int, 0.67 * 1.86 * cores)

# ======================================================================================================================
# Time limit of one observation
# ======================================================================================================================
# The default budget of a case: 64 core hours on Hortense, 4 on the laptop
default_budget_s(cores) = (ON_HORTENSE ? 64 : 4) * 3600.0 / cores
# The time (s) that an observation may use: twice the fair share of what is left of the case budget, kept between min_s and max_s.
# t_case = time() at the start of the case, n_left = observations left (this one included)
obs_seconds_allowed(budget_s, t_case, n_left; min_s, max_s) = clamp(2 * (budget_s - (time() - t_case)) / n_left, min_s, max_s)

# ======================================================================================================================
# Sanity checks for the classical Ising model (J = 1), where we know f and m; the text goes to the column check
# ======================================================================================================================
# f = -ln λ = -(1/N) ln Z. Every bond factor is at most e^β and there are 2^N configurations with 3N bonds: f ≥ -(ln 2 + 3β). All weights are positive, so Z is at least the
# weight e^{3Nβ} of the state with all spins up: f ≤ -3β. High-temperature series: Z = 2^N (cosh β)^{3N} Σ_{closed loops} (tanh β)^{length}, so ln Z / N = ln 2 + 3 ln cosh β + 3 tanh(β)⁴ + ...
const BETAC_ISING = 0.221654626       # simple cubic: Ferrenberg, Xu and Landau, Phys. Rev. E 98, 043301 (2018)
function check_f(β, f)
    isfinite(f) || return "; no result"
    f > -3β + 1.0e-6 && return "; CHECK: f above -3β, unphysical"
    f < -(log(2) + 3β) - 1.0e-6 && return "; CHECK: f below the exact lower bound, unphysical"
    β < BETAC_ISING && f < -(log(2) + 3 * log(cosh(β)) + 3 * tanh(β)^4) - 0.01 && return "; CHECK: f more than 0.01 below the high-temperature series, unphysical"
    return ""
end
# below βc the exact m is 0; near βc a small m of a finite system is expected
check_m(β, m) = β <= BETAC_ISING - 0.01 && abs(m) > 0.05 ? "; CHECK: |m| = $(round(abs(m); sigdigits = 3)) below βc (exact 0)" : ""
