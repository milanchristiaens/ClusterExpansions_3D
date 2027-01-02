# The results of the benchmark of the contraction plans (data/contraction_plans) and of its checks (data/checks/contraction). The benchmark has one folder per number of cores and every
# check one folder, without a folder per run, with one results file per machine (check_contraction_slicing.jl: one per tree and RAM budget). A new run adds its rows to the same file, and plans that are already in it are not timed again.

using FileWatching
# Jobs that run at the same time write to the same files, so every write goes through a lock file next to it
with_file_lock(f, path) = FileWatching.Pidfile.mkpidlock(f, path * ".lock"; stale_age = 60, poll_interval = 0.2)

const BENCH_DATA_DIR = normpath(joinpath(@__DIR__, "..", "..", "..", "data"))

# data/contraction_plans/<folder>/<file> or data/checks/contraction/<check>/<file>, for example data/contraction_plans/cores_4/results_hortense.csv
bench_path(script, file) = joinpath(mkpath(joinpath(BENCH_DATA_DIR, startswith(script, "check_") ? "checks/contraction" : "contraction_plans", script)), file)

# the label of a tree and a RAM budget in the file names of check_contraction_slicing.jl, for example current_3GiB
fmt_gib(x) = isinteger(x) ? string(Int(x)) : string(x)
slicing_label(tree, ram) = "$(tree)_$(fmt_gib(ram))GiB"

# ======================================================================================================================
# The results file of the benchmark: one row per timed plan
# ======================================================================================================================
# The columns are the fields of BENCH_HEADER: bond dimensions, plan name/source/RAM budget/cuts/slices, cost model, the times of every repetition, memory (GiB),
# allocator, environment, BLAS threads, fingerprint and value of the contraction, check, and note (empty, or why the plan was skipped or failed)
const BENCH_HEADER = "chi_env,chi_peps,D,name,source,ram_gib,cuts,slices,flops,peak_gib,times_s,tracked_gib,rss_gib,pool_gib,allocator,env,blas_threads,env_fp,value_re,value_im,check,note"
const BENCH_NCOLS = 22

# Append one row (a NamedTuple with the fields below) to the results file; the file is closed after every row, so the data is on disk.
# r.tmin and r.times: tmin is not written, it is recomputed when reading.
function append_bench_row(path, r)
    note = replace(String(r.note), ',' => ';', '\n' => ' ', '\r' => ' ')
    fields = (r.chi_env, r.chi_peps, r.D, r.name, r.source, r.ram_gib, r.cuts, r.slices, r.flops, r.peak, join(r.times, " "), r.tracked, r.rss, r.pool,
              r.alloc, r.env, r.blas, r.fp, r.re, r.im, r.check, note)
    with_file_lock(() -> open(io -> println(io, join(fields, ",")), path, "a"), path)
    return nothing
end

# Read the results file back into a Vector of NamedTuples with the fields
#   chi_env, chi_peps, D, name, source, ram_gib, cuts, slices, flops, peak, times (Vector), tmin (fastest repetition, NaN if none), tracked, rss, pool, alloc, env, blas, fp, re, im, check, note
# A line that is cut off (for example because the computer was switched off while writing) is ignored.
function read_bench_results(path)
    rows = NamedTuple[]
    isfile(path) || return rows
    for line in Iterators.drop(eachline(path), 1)
        isempty(strip(line)) && continue
        p = split(line, ','; limit = BENCH_NCOLS)
        length(p) == BENCH_NCOLS || continue
        num(i) = (s = strip(p[i]); isempty(s) ? NaN : parse(Float64, s))
        times = isempty(strip(p[11])) ? Float64[] : parse.(Float64, split(strip(p[11])))
        push!(rows, (; chi_env = parse(Int, p[1]), chi_peps = parse(Int, p[2]), D = parse(Int, p[3]), name = String(p[4]), source = String(p[5]), ram_gib = num(6),
            cuts = String(p[7]), slices = num(8), flops = num(9), peak = num(10), times, tmin = isempty(times) ? NaN : minimum(times),
            tracked = num(12), rss = num(13), pool = num(14), alloc = String(p[15]), env = String(p[16]), blas = round(Int, num(17)), fp = num(18),
            re = num(19), im = num(20), check = num(21), note = String(strip(p[22]))))
    end
    return rows
end

# "TREE_CURRENT" -> "current", "OPT_TRUE" -> "opt-true", "ome-flops-sliced" -> "ome-flops", "ome-sc23-sliced" (any number) -> "ome-sc",
# "ome-flops-mincuts" -> "ome-flops-mincuts", "ome-sc23-mincuts" -> "ome-sc-mincuts"; anything else is returned as it is
function tree_kind(source)
    source == "TREE_CURRENT" && return "current"
    source == "OPT_TRUE" && return "opt-true"
    endswith(source, "-mincuts") && return (startswith(source, "ome-flops") ? "ome-flops" : "ome-sc") * "-mincuts"
    startswith(source, "ome-flops") && return "ome-flops"
    startswith(source, "ome-sc") && return "ome-sc"
    return String(source)
end
