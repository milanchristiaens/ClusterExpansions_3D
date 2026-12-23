# Where does the time go? Figures of the timing files that run_ctmrg.jl and run_vbpeps.jl write in every run folder (timing_<case>_<dims>.csv), and make_pepos.jl next to every PEPO file.
# Per run folder: the main phases and the sections with the largest self time, one bar per case. For the files of DETAILS also the five figures of make_timing_plots.

ENV["GKSwstype"] = "nul"

using TimerOutputs
include(joinpath(@__DIR__, "..", "tools", "save_figure.jl"))
include(joinpath(@__DIR__, "..", "tools", "run_tools.jl"))
include(joinpath(@__DIR__, "..", "tools", "timing_io.jl"))
include(joinpath(@__DIR__, "..", "tools", "timing_plots.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
const TASKS = ["comparing_algorithms", "scan_algorithms"]
const PLOT_MODELS = String[]             # empty: every model
const RUNS = String[]                    # names of run folders; empty: the newest run folder with timings of every model
const DETAILS = ["timing_"]              # the five figures for the files whose name contains one of these; for the PEPOs "D3_" (empty: none)
const TOP = 6                            # sections in the self-time figure
const COLORS = [:steelblue, :firebrick, :purple, :darkgreen, :darkorange, :teal, :gray40, :gold3]
# ======================================================================================================================

timing_files(dir) = isdir(dir) ? filter(f -> endswith(f, ".csv") && occursin("timing", f), sort(readdir(dir))) : String[]

function details(dir, file)
    any(d -> occursin(d, file), DETAILS) || return nothing
    name = replace(file, r"\.csv$" => "", "timing_" => "")
    under, under_name = occursin("vbpeps", name) ? ("bPEPS", "bpeps") : occursin("dbeta", name) ? ("", "") : ("leading_boundary", "ctmrg")
    make_timing_plots(read_timer_csv(joinpath(dir, file)), name, dir, name; under, under_name)
    return nothing
end

function plot_run(dir)
    specs = [(; name = replace(f, "timing_" => "", ".csv" => ""), label = replace(f, "timing_" => "", ".csv" => ""), color = COLORS[mod1(i, end)]) for (i, f) in enumerate(timing_files(dir))]
    make_timing_phases_plot(dir, specs; label = basename(dir))
    make_timing_self_plot(dir, specs; label = basename(dir), top = TOP)
    println("saved the timing figures of $dir")
    foreach(f -> details(dir, f), timing_files(dir))
    return nothing
end

function main()
    for task in TASKS, model in (isdir(joinpath(DATA_DIR, task)) ? readdir(joinpath(DATA_DIR, task)) : String[])
        isempty(PLOT_MODELS) || model in PLOT_MODELS || continue
        base = model_data_dir(task, model)
        isdir(base) || continue
        runs = filter(d -> !isempty(timing_files(joinpath(base, d))), sort(readdir(base)))
        runs = isempty(RUNS) ? last(runs, 1) : filter(in(RUNS), runs)
        foreach(d -> plot_run(joinpath(base, d)), runs)
    end
    for model in (isdir(joinpath(DATA_DIR, "pepos")) ? readdir(joinpath(DATA_DIR, "pepos")) : String[])
        dir = joinpath(DATA_DIR, "pepos", model)
        isempty(PLOT_MODELS) || model in PLOT_MODELS || continue
        foreach(f -> details(dir, f), timing_files(dir))
    end
    return nothing
end

main()
