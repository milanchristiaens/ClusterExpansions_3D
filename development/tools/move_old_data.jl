# Converts the data of the old layout (data/profiling, one results file for all models) to the new one: one folder per model in data/comparing_algorithms, data/scan_algorithms, data/checks/<check> and data/pepos.
# All rows are kept, and a second run only adds what is new. The old files themselves go to data/old when no job is in the queue any more (jobs that started before still write to them).
# Runs with other starts of the vbPEPS go to checks/check_vbpeps_starts, PEPSKit against BetterPEPSKit to checks/check_vbpeps_implementations, warm and west_updates runs of CTMRG3D to
# checks/check_ctmrg3d_init/tfim_g0/warm_starts, and single points at other dims (pilots) to scan_algorithms.

include(joinpath(@__DIR__, "run_tools.jl"))
include(joinpath(@__DIR__, "..", "initial_pepos", "models.jl"))

const OLD = joinpath(DATA_DIR, "profiling", "comparing")
const OLD_CHECKS = joinpath(DATA_DIR, "checks")

read_csv(path) = isfile(path) ? (lines = filter(!isempty, readlines(path)); names = Symbol.(split(lines[1], ','));
                                 [Dict(zip(names, String.(split(l, ','; limit = length(names))))) for l in lines[2:end] if l != lines[1] && count(==(','), l) >= length(names) - 1]) : Dict{Symbol, String}[]

# the new lines of every file: file => (header, lines)
const NEW = Dict{String, Tuple{String, Vector{String}}}()
add(path, header, line) = push!(get!(() -> (header, String[]), NEW, path)[2], line)
add_result(dir, name; row...) = add(joinpath(dir, name), RESULTS_HEADER, join((replace(string(get(row, c, "")), ',' => ' ') for c in RESULTS_COLUMNS), ","))

# tfim_g4.5_D3_once -> (tfim_g4.5, local or the method behind the name); ising_g0 is now tfim_g0
function split_model(name)
    name = replace(name, "ising_g0" => "tfim_g0")
    base = argmax(length, filter(k -> startswith(name, k), collect(keys(MODELS))))
    rest = replace(name[(length(base) + 1):end], r"^_D\d+" => "")
    return base, isempty(rest) ? "local" : rest[2:end]
end
pepo_of(base, method) = base == "tfim_g0" && method == "local" ? "exact" : "$(method)_dbeta$(MODELS[base].dbeta)"
start_case(run, case) = occursin("warm", case) ? "warm" : endswith(case, "_k20") || run < "20261130" ? "k20" : occursin("guard", case) || occursin("guard", run) ? "cold_guard" : "cold"

# ----------------------------------------------------------------------------------------------------------------------
# The Ising results (vbPEPS and CTMRG3D at g = 0), with the correlation lengths
# ----------------------------------------------------------------------------------------------------------------------
function convert_ising(path, name, xi)
    for r in read_csv(path)
        run, case, setting = r[:run], r[:case], r[:setting]
        vb = r[:algorithm] == "vbPEPS"
        dir(task) = model_data_dir(task, "tfim_g0")
        if vb && occursin(r"timing|equal|_pk$|_bpk$", run)
            target, case = dir("checks/check_vbpeps_implementations"), occursin("betterpepskit", setting) ? "betterpepskit" : "pepskit"
        elseif vb && endswith(case, "_bp")
            target, case = dir(occursin("_big_", run) ? "comparing_algorithms" : "scan_algorithms"), "vbpeps_bp"
        elseif vb
            target, case = dir("checks/check_vbpeps_starts"), start_case(run, case)
        else
            projectors = replace(case, r"_(cold|warm)(_auto|_w1)?$" => "")
            extra = (occursin("_warm", case) ? "_warm" : "") * (endswith(case, "_w1") ? "_w1" : "")
            projectors in ("svd", "svdclass") && (projectors *= "_P05")
            target, case = isempty(extra) ? dir(occursin(r"_big_|^\d{8}_\d{4}$", run) ? "comparing_algorithms" : "scan_algorithms") : joinpath(dir("checks/check_ctmrg3d_init"), "warm_starts"), projectors * extra
        end
        x = get(xi, (run, r[:beta], r[:chi_peps], r[:chi_env]), Dict{Symbol, String}())
        add_result(target, name; algorithm = r[:algorithm], run, case, pepo = occursin("_exactpepo", setting) ? "exact" : "local_dbeta0.0025", D_CE = r[:D_CE], chi_peps = r[:chi_peps], chi_env = r[:chi_env],
                   beta = r[:beta], obs1_name = "sz", obs1 = r[:m_re], obs2_name = "sx", f = r[:f], iterations = r[:iterations], converged = r[:converged], eps_last = r[:eps_last], timed_out = r[:timed_out],
                   allowed_s = r[:allowed_s], budget_s = r[:budget_s], time_s = r[:time_s], time_ctmrg_s = r[:time_ctmrg_s], time_contract_s = r[:time_contract_s], cores = vb ? "3" : r[:blas_threads], check = r[:check],
                   (k => get(x, k, "") for k in (:xi_psipsi, :delta_psipsi, :xi_psiOpsi, :delta_psiOpsi, :lambda_psipsi, :lambda_psiOpsi))...)
    end
end

# ----------------------------------------------------------------------------------------------------------------------
# The results of the other models
# ----------------------------------------------------------------------------------------------------------------------
const EXPONENT_HEADER = "run,model,pepo,D_CE,chi_env,chi_peps,beta,P,obs1,obs2,iterations,eps_last,converged,time_s,cores,check"
function convert_models(path, name)
    for r in read_csv(path)
        base, method = split_model(r[:model])
        run, case = r[:run], r[:case]
        pepo = base == "bh_a" && run < "20261222_1200" ? "old_dbeta0.005" : pepo_of(base, method)
        if startswith(run, "0_pscan")       # the scan of the exponent P
            P = case == "bp" ? "BP" : string(parse(Int, replace(case, "svd_P" => "", "long" => "")) / (case == "svd_P05" ? 10 : 100))
            add(joinpath(model_data_dir("checks/check_ctmrg3d_exponent", base), "results.csv"), EXPONENT_HEADER,
                join((run, base, pepo, r[:D_CE], r[:chi_env], r[:chi_peps], r[:beta], P, r[:obs1], r[:obs2], r[:iterations], r[:eps_last], r[:converged], r[:time_s], r[:cores], r[:check]), ","))
            continue
        end
        starts = startswith(case, "vbpeps_") && case != "vbpeps_bp"
        add_result(model_data_dir(starts ? "checks/check_vbpeps_starts" : "comparing_algorithms", base), name; algorithm = r[:algorithm], run, case = starts ? start_case(run, case) : case, pepo, D_CE = r[:D_CE],
                   chi_peps = r[:chi_peps], chi_env = r[:chi_env], beta = r[:beta], obs1_name = r[:obs1_name], obs1 = r[:obs1], obs2_name = r[:obs2_name], obs2 = r[:obs2], iterations = r[:iterations],
                   converged = r[:converged], eps_last = r[:eps_last], timed_out = r[:timed_out], time_s = r[:time_s], cores = r[:cores], check = r[:check])
    end
end

# ----------------------------------------------------------------------------------------------------------------------
# The checks with one results file for all models
# ----------------------------------------------------------------------------------------------------------------------
const ITE = "check_imaginary_time_evolution_bp"          # the old check pepo_methods
function split_check(check, file, model_of; new_check = check, header = identity, line = (r, l) -> l)
    path = joinpath(OLD_CHECKS, check, file)
    isfile(path) || return nothing
    lines = readlines(path)
    names = Symbol.(split(lines[1], ','))
    for l in lines[2:end]
        (l == lines[1] || count(==(','), l) < length(names) - 1) && continue
        r = Dict(zip(names, String.(split(l, ','; limit = length(names)))))
        add(joinpath(model_data_dir("checks/$new_check", model_of(r)), "results.csv"), header(lines[1]), line(r, l))
    end
end

# ----------------------------------------------------------------------------------------------------------------------
# Files that only change place
# ----------------------------------------------------------------------------------------------------------------------
function copy_files()
    copies = Pair{String, String}[]
    here(dir) = isdir(dir) ? readdir(dir) : String[]
    # PEPO files (the exact one is made again by make_pepos.jl: it now has both observables)
    for f in here(joinpath(DATA_DIR, "pepos"))
        k = match(r"^model_3D_(.+)_D(\d+)_dbeta([0-9.]+?)(?:_([a-z].*))?\.jld2$", f)
        (k === nothing || k[1] == "ising_g0" || !haskey(MODELS, k[1]) || k[4] == "bp") && continue
        push!(copies, joinpath(DATA_DIR, "pepos", f) => joinpath(DATA_DIR, "pepos", k[1], "D$(k[2])_$(something(k[4], "local"))_dbeta$(k[3]).jld2"))
    end
    # the timings of the runs and the final states of the vbPEPS
    for script in ("ising_model_3D_CE_CTMRG_compare", "ising_model_3D_CE_vbPEPS_compare"), run in here(joinpath(OLD, script)), f in here(joinpath(OLD, script, run))
        (startswith(f, "timing_") && endswith(f, ".csv")) || f == "settings.txt" || continue
        push!(copies, joinpath(OLD, script, run, f) => joinpath(model_data_dir(occursin(r"_big_|^\d{8}_\d{4}$", run) ? "comparing_algorithms" : "scan_algorithms", "tfim_g0"), run, f))
    end
    for run in here(joinpath(OLD, "vbpeps_states")), f in here(joinpath(OLD, "vbpeps_states", run))
        push!(copies, joinpath(OLD, "vbpeps_states", run, f) => joinpath(model_data_dir("scan_algorithms", "tfim_g0"), run, "states", f))
    end
    # the checks of the classical Ising model: their csv files and run folders
    for check in ("check_ctmrg3d_init", "check_ctmrg3d_eigensolvers", "check_ctmrg3d_west_updates", "check_vbpeps_diff_env", "check_vbpeps_decompositions"), f in here(joinpath(OLD_CHECKS, check))
        path = joinpath(OLD_CHECKS, check, f)
        endswith(f, ".csv") && push!(copies, path => joinpath(OLD_CHECKS, check, "tfim_g0", f))
        isdir(path) && isfile(joinpath(path, "results.csv")) && !haskey(MODELS, f) && append!(copies, [joinpath(path, g) => joinpath(OLD_CHECKS, check, "tfim_g0", f, g) for g in readdir(path)])
    end
    for (from, to) in copies
        isfile(to) && continue
        mkpath(dirname(to))
        cp(from, to)
    end
    return length(copies)
end

# everything of the old layout goes to data/old (data/old_2, ... if it exists)
function put_away()
    n = 1
    base(n) = joinpath(DATA_DIR, n == 1 ? "old" : "old_$n")
    while ispath(base(n)); n += 1; end
    away(path) = ispath(path) && (to = joinpath(base(n), relpath(path, DATA_DIR)); mkpath(dirname(to)); mv(path, to))
    away(joinpath(DATA_DIR, "profiling"))
    isdir(joinpath(DATA_DIR, "pepos")) && foreach(f -> endswith(f, ".jld2") && away(joinpath(DATA_DIR, "pepos", f)), readdir(joinpath(DATA_DIR, "pepos")))
    foreach(c -> away(joinpath(OLD_CHECKS, c)), ("vbpeps", "vbpeps_implementations", "pepo_methods", "pepo_fidelity", "pepo_high_beta", "check_vbpeps_fresh_env"))
    # in the folder of a check only the folders of the models stay
    for check in (isdir(OLD_CHECKS) ? readdir(OLD_CHECKS) : String[]), f in (isdir(joinpath(OLD_CHECKS, check)) ? readdir(joinpath(OLD_CHECKS, check)) : String[])
        haskey(MODELS, f) || away(joinpath(OLD_CHECKS, check, f))
    end
    return ispath(base(n)) ? base(n) : "(nothing)"
end

function main()
    jobs = ON_HORTENSE ? filter(!isempty, split(read(`squeue --me -h -o %j`, String), '\n')) : String[]
    xi = Dict((r[:run], r[:beta], r[:chi_peps], r[:chi_env]) => r for r in read_csv(joinpath(OLD, "ising_model_3D_CE_vbpeps_xi.csv")))
    # hortense_results.csv is the copy of the Hortense file on the laptop
    convert_ising(joinpath(OLD, "ising_model_3D_CE_results.csv"), RESULTS_NAME, xi)
    convert_ising(joinpath(OLD, "hortense_results.csv"), "results.csv", xi)
    convert_models(joinpath(OLD, "models_3D_CE_results.csv"), "results.csv")
    split_check("pepo_methods", "results.csv", r -> split_model(r[:model])[1]; new_check = ITE)
    # and those that already had one file per model
    foreach(m -> split_check(joinpath("pepo_methods", m), "results.csv", _ -> m; new_check = ITE), filter(m -> haskey(MODELS, m), isdir(joinpath(OLD_CHECKS, "pepo_methods")) ? readdir(joinpath(OLD_CHECKS, "pepo_methods")) : String[]))
    split_check("check_ctmrg3d_exponent", "results.csv", r -> split_model(r[:model])[1]; header = _ -> EXPONENT_HEADER,
                line = (r, l) -> ((base, method) = split_model(r[:model]); join((r[:run], base, pepo_of(base, method), (r[k] for k in (:D_CE, :chi_env, :chi_peps, :beta, :P, :obs1, :obs2, :iterations, :eps_last, :converged, :time_s, :cores, :check))...), ",")))
    for (path, (header, lines)) in sort(collect(NEW); by = first)
        mkpath(dirname(path))
        isfile(path) || write(path, header * "\n")
        there = readlines(path)
        first(there) == header || error("$path has another header: move it away first")
        new = setdiff(lines, there)
        open(io -> foreach(l -> println(io, l), new), path, "a")
        println(rpad(relpath(path, DATA_DIR), 75), length(new), " rows")
    end
    println(copy_files(), " files copied to their new place")
    isempty(jobs) ? println("the old files are in $(put_away())") : println("still in the queue: $(join(jobs, ", ")). The old files stay in place: run this script again when these jobs have finished")
    return nothing
end

main()
