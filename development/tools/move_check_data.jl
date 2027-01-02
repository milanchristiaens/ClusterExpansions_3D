# Moves the results of the checks to one folder per kind: data/checks/ctmrg, data/checks/vbpeps and data/checks/imaginary_time_evolution, with one results.csv per check and model.
# Jobs of the checks that are in the queue still write to the old folders, so then those stay in place and we only copy their rows; a second run adds what is new.
# When there are no such jobs any more, everything of the old layout goes to data/old_checks.

include(joinpath(@__DIR__, "runs", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "initial_pepos", "models.jl"))

const CHECKS = joinpath(DATA_DIR, "checks")
const KINDS = ("ctmrg", "vbpeps", "imaginary_time_evolution")
here(dirs...) = (d = joinpath(CHECKS, dirs...); isdir(d) ? sort(readdir(d)) : String[])
models(check) = filter(m -> haskey(MODELS, m), here(check))

# header and complete lines of a file (a job may be writing the last one)
function read_lines(path...)
    file = joinpath(CHECKS, path...)
    isfile(file) || return nothing
    lines = filter(!isempty, readlines(file))
    isempty(lines) && return nothing
    n = count(==(','), lines[1])
    return lines[1], filter(l -> l != lines[1] && count(==(','), l) == n, lines[2:end])
end
function put(kind, check, model, file, header, lines, key)
    isempty(lines) && return nothing
    put_rows(joinpath(model_data_dir("checks/$kind/$check", model), file), header, lines; key)
    println(rpad("$kind/$check/$model/$file", 70), length(lines), " rows")
    return nothing
end

# ----------------------------------------------------------------------------------------------------------------------
# The checks of CTMRG3D
# ----------------------------------------------------------------------------------------------------------------------
# The files <date>_<time>.csv: their name becomes the column run. newest: only the last file (an older one comes from other settings)
function dated_files(old, new, key; newest)
    for model in models(old)
        files = filter(f -> occursin(r"^\d{8}_\d{4}.*\.csv$", f), here(old, model))
        for f in (newest ? files[max(end, 1):end] : files)
            x = read_lines(old, model, f)
            x === nothing || put("ctmrg", new, model, "results.csv", "run," * x[1], (splitext(f)[1] * ",") .* x[2], key)
        end
    end
end

# one file per kind of projectors -> the column projectors, behind pepo
function exponent()
    for model in models("check_ctmrg3d_exponent"), (file, projectors) in ("results.csv" => "svd", "results_svd_class.csv" => "svd_class", "results_oblique.csv" => "oblique", "results_oblique_class.csv" => "oblique_class")
        x = read_lines("check_ctmrg3d_exponent", model, file)
        x === nothing && continue
        insert(line, value) = (p = split(line, ','); join([p[1:3]; value; p[4:end]], ","))
        put("ctmrg", "check_ctmrg_exponent", model, "results.csv", insert(x[1], "projectors"), insert.(x[2], projectors), ("pepo", "projectors", "D_CE", "chi_env", "chi_peps", "beta", "P"))
    end
end

function real_complex()
    for model in models("check_ctmrg3d_real_complex")
        x = read_lines("check_ctmrg3d_real_complex", model, "results.csv")
        x === nothing || put("ctmrg", "check_ctmrg_real_complex", model, "results.csv", x..., ("case", "pepo", "D_CE", "chi_peps", "chi_env", "beta"))
    end
end

# ----------------------------------------------------------------------------------------------------------------------
# The checks of the vbPEPS: the versions, the starts and the extra term of the gradient were in one folder; the time of the compilation becomes a column
# ----------------------------------------------------------------------------------------------------------------------
function vbpeps()
    old, key = "check_vbpeps_versions", ("version", "chi_env", "chi_peps", "beta", "seed")
    for model in models(old)
        # the check of a line: column 2 is the version. bh_b has only the starts
        check(line) = (v = split(line, ',')[2]; v == "ours_term" ? "check_vbpeps_diff_env" : startswith(v, "start_") || model == "bh_b" ? "check_vbpeps_starts" : "check_vbpeps_versions")
        warmup = read_lines(old, model, "results_warmup.csv")
        compile = Dict(Tuple(p[1:4]) => parse(Float64, p[5]) - parse(Float64, p[6]) for p in split.(warmup === nothing ? String[] : warmup[2], ','))
        for file in ("results.csv", "results_traces.csv")
            x = read_lines(old, model, file)
            x === nothing && continue
            header, lines = x
            if file == "results.csv"        # compile_s stands before cores and check
                insert(line, value) = (p = split(line, ','); join([p[1:end-2]; value; p[end-1:end]], ","))
                header = insert(header, "compile_s")
                lines = [insert(l, csv_field(get(compile, Tuple(split(l, ',')[1:4]), NaN))) for l in lines]
            end
            for c in unique(check.(lines))
                put("vbpeps", c, model, file, header, filter(l -> check(l) == c, lines), key)
            end
        end
    end
end

# ----------------------------------------------------------------------------------------------------------------------
# The check of the imaginary time evolution keeps its files, so its folder only changes place. Jobs in the queue find it through a link
# ----------------------------------------------------------------------------------------------------------------------
function imaginary_time_evolution(jobs)
    old, new = joinpath(CHECKS, "check_imaginary_time_evolution"), joinpath(CHECKS, "imaginary_time_evolution")
    if isdir(old) && !islink(old) && !ispath(new)
        mv(old, new)
        isempty(jobs) || symlink("imaginary_time_evolution", old)
        println("imaginary_time_evolution: the whole folder")
    end
    isempty(jobs) && islink(old) && rm(old)
    return nothing
end

# ----------------------------------------------------------------------------------------------------------------------
# The old folders
# ----------------------------------------------------------------------------------------------------------------------
function put_away(jobs)
    n = 1
    base(n) = joinpath(DATA_DIR, n == 1 ? "old_checks" : "old_checks_$n")
    while ispath(base(n)); n += 1; end
    away(path...) = (to = joinpath(base(n), path...); mkpath(dirname(to)); mv(joinpath(CHECKS, path...), to))
    in_use = isempty(jobs) ? () : ("check_ctmrg3d_init", "check_ctmrg3d_eigensolvers", "check_ctmrg3d_real_complex", "check_vbpeps_versions", "check_imaginary_time_evolution", "check_imaginary_time_evolution_vbpeps")
    foreach(away, filter(d -> !(d in KINDS) && !(d in in_use), here()))
    # an old check had the name of a new folder
    foreach(f -> away("vbpeps", f), filter(f -> !startswith(f, "check_"), here("vbpeps")))
    # a table that the plot script made
    foreach(m -> isfile(joinpath(CHECKS, "imaginary_time_evolution", m, "summary.csv")) && away("imaginary_time_evolution", m, "summary.csv"), here("imaginary_time_evolution"))
    println(ispath(base(n)) ? "the old files are in $(base(n))" : "no old files to put away")
    return nothing
end

function main()
    jobs = ON_HORTENSE ? filter(j -> occursin(r"^(check_|versions_|itv_)", j), split(read(`squeue --me -h -o %j`, String), '\n')) : SubString{String}[]
    dated_files("check_ctmrg3d_init", "check_ctmrg_init", ("chi_env", "chi_peps", "D_CE", "beta", "projectors", "init", "seed"); newest = true)
    dated_files("check_ctmrg3d_west_updates", "check_ctmrg_west_updates", ("chi_env", "chi_peps", "D_CE", "beta", "projectors", "west_updates"); newest = true)
    dated_files("check_ctmrg3d_eigensolvers", "check_ctmrg_eigensolvers", ("part", "chi_env", "chi_peps", "D", "beta", "solver", "warm"); newest = false)
    exponent()
    real_complex()
    vbpeps()
    imaginary_time_evolution(jobs)
    put_away(jobs)
    isempty(jobs) || println("still in the queue: $(join(jobs, ", ")). Run this script again when these jobs have finished")
    return nothing
end

main()
