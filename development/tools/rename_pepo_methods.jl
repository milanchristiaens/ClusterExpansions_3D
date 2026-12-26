# Gives the saved data the new names of two truncation methods of the PEPOs: step is now local, and uniform is now local_bp (PEPO_METHODS in models.jl).
# We rename the PEPO files, the entries of the columns pepo and method in the csv files, and the entry pepo in the PEPO files and in the saved states of the vbPEPS.
# A csv file that changes is first copied to data/old_names. A second run changes nothing. No job may be running, because it could still write to these files.

using JLD2

const DATA_DIR = normpath(joinpath(@__DIR__, "..", "..", "data"))
const BACKUP_DIR = joinpath(DATA_DIR, "old_names")
const NEW_NAMES = ("step" => "local", "uniform" => "local_bp")

# step, step_dbeta0.005, uniform, uniform_dbeta0.005 and uniform_w0.0001 (with or without _dbeta) get the new name, everything else stays
function new_name(name)
    for (old, new) in NEW_NAMES
        occursin(Regex("^$old(_w[0-9.]+)?(_dbeta[0-9.]+)?\$"), name) && return new * name[(length(old) + 1):end]
    end
    return name
end

# D3_step_dbeta0.005.jld2, D3_step_dbeta0.005_seconds.csv, ...
function new_file_name(file)
    k = match(r"^(D\d+_)(.+_dbeta[0-9.]*[0-9])(_[a-z]+)?(\.[a-z0-9]+)$", file)
    return k === nothing ? file : k[1] * new_name(k[2]) * something(k[3], "") * k[4]
end

function rename_csv(path)
    lines = readlines(path; keep = true)
    isempty(lines) && return false
    names = split(chomp(first(lines)), ',')
    columns = findall(in(("pepo", "method")), names)
    isempty(columns) && return false
    new = map(enumerate(lines)) do (i, line)
        fields = split(line, ','; limit = length(names))
        (i == 1 || length(fields) < length(names)) && return line
        join((j in columns ? new_name(f) : f for (j, f) in enumerate(fields)), ',')
    end
    new == lines && return false
    backup = joinpath(BACKUP_DIR, relpath(path, DATA_DIR))
    mkpath(dirname(backup))
    isfile(backup) || cp(path, backup)
    write(path, join(new))
    return true
end

function rename_jld2(path)
    name = jldopen(f -> haskey(f, "pepo") ? f["pepo"] : nothing, path, "r")
    (name isa AbstractString && new_name(name) != name) || return false
    # we change a copy, so that the file is never half written
    tmp = path * "_tmp"
    cp(path, tmp; force = true)
    jldopen(tmp, "r+") do f
        delete!(f, "pepo")
        f["pepo"] = new_name(name)
    end
    mv(tmp, path; force = true)
    return true
end

function main()
    csvs = jld2s = files = 0
    for (dir, _, names) in collect(walkdir(DATA_DIR))
        (startswith(dir, BACKUP_DIR) || startswith(dir, joinpath(DATA_DIR, "old"))) && continue
        for file in names
            path = joinpath(dir, file)
            endswith(file, ".csv") && rename_csv(path) && (csvs += 1; println("csv    ", relpath(path, DATA_DIR)))
            endswith(file, ".jld2") && rename_jld2(path) && (jld2s += 1)
            to = joinpath(dir, new_file_name(file))
            to == path && continue
            if ispath(to)
                @warn "$(relpath(to, DATA_DIR)) exists already, so $(relpath(path, DATA_DIR)) keeps its name"
                continue
            end
            mv(path, to)
            files += 1
            println("file   ", relpath(path, DATA_DIR), " -> ", basename(to))
        end
    end
    println("Changed: $csvs csv files (copies in $BACKUP_DIR), the entry pepo of $jld2s jld2 files, $files file names")
    return nothing
end
main()
