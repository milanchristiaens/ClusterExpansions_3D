# Moves the PEPO files and the results of the old methods bp_beta and bp_beta_plus to data/old_bp_beta, because the name bp_beta now belongs to another rule and both may not be mixed in one figure.
# In a csv file we only move the rows of these methods, all other rows stay where they are. No job may be running, and it runs only once: when data/old_bp_beta exists it changes nothing.

const DATA_DIR = normpath(joinpath(@__DIR__, "..", "..", "data"))
const OLD_DIR = joinpath(DATA_DIR, "old_bp_beta")
old_name(name) = occursin(r"^bp_beta(_plus)?(_D[0-9]+)?(_dbeta[0-9.]+)?$", name)
old_pepo_file(file) = occursin(r"^D\d+_bp_beta(_plus)?(_D[0-9]+)?_dbeta", file)

# the rows with an old method in the column pepo or method go to the same file in data/old_bp_beta, with the header
function move_rows(path)
    lines = readlines(path; keep = true)
    isempty(lines) && return 0
    names = split(chomp(first(lines)), ',')
    columns = findall(in(("pepo", "method")), names)
    old = [i > 1 && any(j -> old_name(split(line, ','; limit = length(names) + 1)[j]), filter(<=(count(==(','), line) + 1), columns)) for (i, line) in enumerate(lines)]
    any(old) || return 0
    to = joinpath(OLD_DIR, relpath(path, DATA_DIR))
    mkpath(dirname(to))
    write(to, lines[1] * join(lines[old]))
    write(path, join(lines[.!old]))
    return count(old)
end

function main()
    isdir(OLD_DIR) && return println("$OLD_DIR exists already: nothing to do")
    files = [joinpath(dir, file) for (dir, _, names) in walkdir(DATA_DIR) if !startswith(relpath(dir, DATA_DIR), "old") for file in names]
    mkpath(OLD_DIR)
    rows = pepos = 0
    for path in files
        if old_pepo_file(basename(path))
            to = joinpath(OLD_DIR, relpath(path, DATA_DIR))
            mkpath(dirname(to))
            mv(path, to)
            pepos += 1
        elseif endswith(path, ".csv")
            n = move_rows(path)
            n > 0 && println(rpad(n, 5), " rows of ", relpath(path, DATA_DIR))
            rows += n
        end
    end
    println("Moved $rows rows and $pepos PEPO files to $OLD_DIR")
    return nothing
end
main()
