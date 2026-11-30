# Restores the rows of the models results file that were lost when two jobs wrote to it at the same time. Lines with the wrong number of columns
# are dropped, and every observation printed in the given job logs (.o files) that has no row yet (same model, algorithm, run, case and β) is added
# again from its OBS line. With DRY_RUN = true it only prints what it would change (CE_RESTORE_DRY_RUN=false in the environment sets it to false).

# ======================================================================================================================
# Settings (the job logs are the arguments of the script)
# ======================================================================================================================
const DRY_RUN = get(ENV, "CE_RESTORE_DRY_RUN", "true") != "false"
const RESULTS_PATH = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "profiling", "comparing", "models_3D_CE_results.csv"))
const LOG_FILES = ARGS
const DEFAULT_CORES = 4         # cores of a restored row when the run has no row left to take them from
# ======================================================================================================================

const HEADER = split("model,algorithm,run,case,beta,D_CE,chi_peps,chi_env,obs1_name,obs1,obs2_name,obs2,iterations,converged,eps_last,timed_out,time_s,cores,check", ',')
const NCOL = length(HEADER)
import FileWatching

# the same formatting as append_models_row in compare_tools.jl (floats with 12 digits, missing values empty)
fld(x) = x isa AbstractFloat ? (isnan(x) ? "" : string(round(x; sigdigits = 12))) : replace(string(x), ',' => ' ')
rowkey(model, alg, run, case, β) = (model, alg, run, case, round(parse(Float64, β); digits = 8))

const RE_RUN = r"Info: (\S+): PEPOs of .*, run (\S+), results"
const RE_CASE = r"Info: ===== (\S+), (vbPEPS )?case (\S+), \(χenv, χpeps, D_CE\) = \((\d+), (\d+), (\d+)\)"
const RE_BP = r"^OBS bp β = (\S+): (\S+) = (\S+), (\S+) = (\S+), (\d+) iterations, (converged|not converged)"
const RE_CTM = r"^OBS (\S+) β = (\S+): (\S+) = (\S+), (\S+) = (\S+), (\d+) iterations, ϵ = (\S+), (\S+) s, (.*); peak RSS"
const RE_VB = r"^OBS (\S+) β = (\S+): (\S+) = (\S+), (\S+) = (\S+), f = \S+, calls = (\d+), (\S+) s, (.*); peak RSS"
const RE_ERR = r"Error: OBS (\S+) β = (\S+) failed"

# The rows of one job log, in the column order of the results file (cores still empty, filled in later)
function rows_of_log(path)
    lines = readlines(path)
    model = run = nothing; alg = ""; case = ""; dims = nothing
    # BP is printed before the first case: we take D_CE from the first case header of the log
    for l in lines
        m = match(RE_CASE, l)
        m === nothing || (dims = parse.(Int, (m[4], m[5], m[6])); break)
    end
    rows = Vector{Vector{Any}}()
    for (i, l) in enumerate(lines)
        if (m = match(RE_RUN, l)) !== nothing
            model, run = m[1], m[2]
        elseif (m = match(RE_CASE, l)) !== nothing
            alg = m[2] === nothing ? "CTMRG3D" : "vbPEPS"; case = m[3]; dims = parse.(Int, (m[4], m[5], m[6]))
        elseif run !== nothing && dims !== nothing && (m = match(RE_BP, l)) !== nothing
            conv = m[7] == "converged"
            push!(rows, Any[model, "BP", run, "bp", m[1], dims[3], 0, 0, m[2], parse(Float64, m[3]), m[4], parse(Float64, m[5]), parse(Int, m[6]), conv, NaN, false,
                            NaN, 1, conv ? "ok" : "not converged"])
        elseif run !== nothing && alg == "CTMRG3D" && (m = match(RE_CTM, l)) !== nothing
            push!(rows, Any[model, alg, run, m[1], m[2], dims[3], dims[2], dims[1], m[3], parse(Float64, m[4]), m[5], parse(Float64, m[6]), parse(Int, m[7]),
                            startswith(m[10], "ok"), parse(Float64, m[8]), occursin("timed out", m[10]), parse(Float64, m[9]), nothing, m[10]])
        elseif run !== nothing && alg == "vbPEPS" && (m = match(RE_VB, l)) !== nothing
            push!(rows, Any[model, alg, run, m[1], m[2], dims[3], dims[2], dims[1], m[3], parse(Float64, m[4]), m[5], parse(Float64, m[6]), parse(Int, m[7]),
                            startswith(m[9], "ok"), NaN, occursin("timed out", m[9]), parse(Float64, m[8]), nothing, m[9]])
        elseif run !== nothing && (m = match(RE_ERR, l)) !== nothing && m[1] == case
            # the first line of the error message, a few lines below "exception ="
            j = findnext(s -> occursin("exception =", s), lines, i)
            msg = j === nothing || j == length(lines) ? "" : strip(replace(lines[j + 1], r"^[│\s]*" => ""))
            push!(rows, Any[model, alg, run, case, m[2], dims[3], dims[2], dims[1], "", NaN, "", NaN, 0, false, NaN, false, NaN, nothing, "ERROR: " * first(msg, 120)])
        end
    end
    run === nothing && println("$path: no run found (is it a log of models_3D_CE_bp_compare.jl or models_3D_CE_vbpeps_compare.jl?)")
    return rows
end

# under the same lock file as append_models_row, so a running job cannot append between reading and writing the file
main() = FileWatching.Pidfile.mkpidlock(restore, RESULTS_PATH * ".lock"; stale_age = 60, poll_interval = 0.2)

function restore()
    isfile(RESULTS_PATH) || error("no results file $RESULTS_PATH")
    lines = readlines(RESULTS_PATH)
    first(lines) == join(HEADER, ',') || error("the first line of $RESULTS_PATH is not the header of the models results")
    good = filter(l -> count(==(','), l) == NCOL - 1, lines[2:end])
    broken = filter(l -> count(==(','), l) != NCOL - 1, lines[2:end])
    println("$RESULTS_PATH: $(length(lines) - 1) rows, $(length(broken)) broken")
    foreach(l -> println("  drop: ", first(l, 150)), broken)
    have = Set{Any}()
    cores = Dict{Tuple{String, String, String}, String}()
    for l in good
        p = split(l, ',')
        push!(have, rowkey(p[1], p[2], p[3], p[4], p[5]))
        p[2] == "BP" || (cores[(p[1], p[2], p[3])] = p[18])
    end
    new = String[]
    for path in LOG_FILES
        for r in rows_of_log(path)
            k = rowkey(r[1], r[2], r[3], r[4], r[5])
            k in have && continue
            push!(have, k)
            r[18] === nothing && (r[18] = get(cores, (r[1], r[2], r[3]), string(DEFAULT_CORES)))
            r[5] = parse(Float64, r[5])
            push!(new, join(map(fld, r), ","))
            println("  add ($(basename(path))): ", first(new[end], 150))
        end
    end
    println("$(length(broken)) lines to drop, $(length(new)) rows to add")
    (isempty(broken) && isempty(new) || DRY_RUN) && return nothing
    backup = RESULTS_PATH * ".bak_" * Libc.strftime("%Y%m%d_%H%M%S", time())
    cp(RESULTS_PATH, backup)
    open(RESULTS_PATH, "w") do io
        foreach(l -> println(io, l), [lines[1]; good; new])
    end
    println("done (backup: $backup)")
    return nothing
end

main()
