# Check of the extra term of the gradient of the vbPEPS (fast_bpeps.jl): differentiate_environment = false (fixed environment) against true (with d(cost)/d(env) · d(env)/d(ψ), ImplicitGradient); prints numbers, tests nothing.
# For every set in DIMS and every β in BETAS it runs one cold observation for each value from the same BP start, and stores f, m, the number of cost-function calls and the time.

using TensorKit
using TimerOutputs
using Random
using LinearAlgebra
using JLD2

basename(dirname(Base.active_project())) == "fast_vbpeps" ||
    error("Run this check in the BetterPEPSKit environment: julia -t 2 --project=development/fast_vbpeps development/checks/vbpeps/check_vbpeps_diff_env.jl")
include(joinpath(@__DIR__, "..", "..", "fast_vbpeps", "fast_bpeps.jl"))           # module FastBpeps
using BetterPEPSKit
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "pepos.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
const DIMS = [(14, 2, 2), (27, 3, 3)]    # (χenv, χpeps, D_CE): a laptop and a Hortense set
# The β (must be in the PEPO file); a job can choose others with the environment variable CE_CHECK_BETAS, separated by _ (for example 0.2_0.22)
const BETAS = haskey(ENV, "CE_CHECK_BETAS") ? parse.(Float64, split(ENV["CE_CHECK_BETAS"], "_")) : [0.19, 0.21, 0.25]   # default: below, near and above βc ≈ 0.2217
const DIFFS = [false, true]              # differentiate_environment
const MAX_SECONDS = 3600.0               # time limit of one observation (s)
const SEED = 1000
const BLAS_THREADS = 1                   # as run_vbpeps.jl: one Julia thread per core, 1 BLAS thread

model_of(D_CE) = "tfim_g0_D$D_CE"     # D_CE = 2: the exact PEPO

# The settings of the vbPEPS, with a stricter boundary CTMRG than VBPEPS_KWARGS of vbpeps_tools.jl
const FAST_KWARGS = (; boundary_c4v = true, symmetric = true, sparse = true, truncation_window = 4, truncation_rtol = 1.0e-3, gradient_maxiter = 20,
                     gradient_krylovdim = 30, boundary_tol = 1.0e-10, boundary_maxiter = 1500, boundary_verbosity = 1, gradient_tol = 1.0e-6,
                     optimizer_memory = 64, optimizer_tol = 1.0e-5, optimizer_maxiter = 100, optimizer_verbosity = 1)

# ======================================================================================================================
# Main
# ======================================================================================================================
const HEADER = "chi_env,chi_peps,D_CE,beta,diff_env,f,m,calls,timed_out,time_s,check"

function main()
    BLAS.set_num_threads(BLAS_THREADS)
    outdir = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "checks", "check_vbpeps_diff_env", "tfim_g0"))
    mkpath(outdir)
    path = joinpath(outdir, Libc.strftime("%Y%m%d_%H%M", time()) * ".csv")
    write(path, HEADER * "\n")
    @info "Results: $path (threads = $(Threads.nthreads()), BLAS threads = $(BLAS.get_num_threads()))"

    # Warm-up (compilation, not stored): the first set and β, both values, one LBFGS iteration
    let (chienv, chipeps, D_CE) = DIMS[1], inp = only(load_bpeps_tensors(model_of(D_CE), BETAS[1:1])), t0 = time()
        for diff in DIFFS
            FastBpeps.run_observation("warmup", inp.O, inp.M, bp_start_state(inp, chipeps), chipeps, chienv; warm = false, seed = SEED,
                                      FAST_KWARGS..., differentiate_environment = diff, optimizer_maxiter = 1, max_seconds = MAX_SECONDS)
        end
        @info "Warm-up took $(round(time() - t0; digits = 1)) s"
    end

    rows = NamedTuple[]
    for (chienv, chipeps, D_CE) in DIMS
        inputs = load_bpeps_tensors(model_of(D_CE), BETAS)
        for (i, β) in enumerate(BETAS), diff in DIFFS
            FastBpeps.reset_timer()
            t0 = time()
            r = try
                res = FastBpeps.run_observation("check", inputs[i].O, inputs[i].M, bp_start_state(inputs[i], chipeps), chipeps, chienv; warm = false, seed = SEED,
                                                FAST_KWARGS..., differentiate_environment = diff, max_seconds = MAX_SECONDS)
                (; f = res.cost, m = real(res.m[1]), calls = res.numfg, timed_out = res.timed_out, time_s = time() - t0, check = "ok")
            catch err
                @error "($chienv, $chipeps, $D_CE) β = $β diff = $diff failed" exception = (err, catch_backtrace())
                (; f = NaN, m = NaN, calls = 0, timed_out = false, time_s = time() - t0, check = "ERROR: " * first(sprint(showerror, err), 100))
            end
            open(path, "a") do io
                println(io, join((chienv, chipeps, D_CE, β, diff, r.f, r.m, r.calls, r.timed_out, round(r.time_s; digits = 2), replace(r.check, "," => ";")), ","))
            end
            push!(rows, (; dims = (chienv, chipeps, D_CE), β, diff, r...))
            println("RUN ($chienv, $chipeps, $D_CE) β = $β diff_env = $diff: f = $(r.f), m = $(r.m), $(r.calls) calls, timed out = $(r.timed_out), ",
                    "$(round(r.time_s; digits = 1)) s, $(r.check)")
            flush(stdout)
        end
    end

    println("\n===== fixed (false) against differentiated (true) environment =====")
    println(rpad("(χenv, χpeps, D_CE)", 21), rpad("β", 7), rpad("|Δf|", 12), rpad("|Δ|m||", 12), rpad("calls false/true", 18), "time false/true (s)")
    for (dims, β) in unique((r.dims, r.β) for r in rows)
        a = filter(r -> r.dims == dims && r.β == β && !r.diff, rows)
        b = filter(r -> r.dims == dims && r.β == β && r.diff, rows)
        (isempty(a) || isempty(b)) && continue
        a, b = a[1], b[1]
        println(rpad("$dims", 21), rpad(β, 7), rpad(round(abs(a.f - b.f); sigdigits = 3), 12), rpad(round(abs(abs(a.m) - abs(b.m)); sigdigits = 3), 12),
                rpad("$(a.calls)/$(b.calls)", 18), "$(round(a.time_s; digits = 1))/$(round(b.time_s; digits = 1))")
    end
    @info "Peak memory of the process $(round(Sys.maxrss() / 2^30; digits = 2)) GiB"
    return nothing
end

main()
