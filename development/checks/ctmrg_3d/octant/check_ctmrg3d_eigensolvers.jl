# Check of the eigensolvers of ρ_F in CTMRG3DOctant; prints numbers, tests nothing. Real O: :subspace, :block_lanczos, :dense_block_lanczos and :dense_eigen (the exact Ising PEPO);
# complex O: :arnoldi, :dense_arnoldi and :dense_eigen (for example xy_h1.5_D5, from its PEPO file).
# Part 1 (one step): on the same converged environment every solver finds P_c once; we compare the time, the number of products ρ_F·v and the eigenvalues and
# eigenvectors with :dense_eigen. Part 2 (whole runs): every solver runs the octant from the same cold start; we compare iterations, time and m.

using TensorKit
using TensorKitTensors
using MPSKit
using PEPSKit
using ClusterExpansions
using LinearAlgebra
using Printf
using JLD2
const CE = ClusterExpansions

include(joinpath(@__DIR__, "..", "..", "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "initial_pepos", "pepos.jl"))

# ======================================================================================================================
# Settings (a Hortense job may pass CE_CHECK_MODEL, CE_CHECK_DIMS, for example 16_6, CE_CHECK_BETAS, for example 0.21_0.23, CE_CHECK_PARTS and CE_CHECK_MAXITER)
# ======================================================================================================================
const MODEL = get(ENV, "CE_CHECK_MODEL", "tfim_g0")
const M = model_settings(MODEL)
const IS_COMPLEX = has_complex_pepo(M) && M.D_CE > 3      # the traced O of bh_a and xy_h1.5 is complex for D_CE > 3
const DIMS = [Tuple(parse.(Int, split(x, "_"))) for x in split(get(ENV, "CE_CHECK_DIMS", IS_COMPLEX ? "6_3+8_4" : "8_3+12_4"), "+")]    # (χenv, χpeps)
const BETAS = parse.(Float64, split(get(ENV, "CE_CHECK_BETAS", IS_COMPLEX ? "1.12_1.25" : "0.21_0.23"), "_"))
const PARTS = parse.(Int, split(get(ENV, "CE_CHECK_PARTS", "1+2"), "+"))     # which parts run
const SOLVERS = IS_COMPLEX ? [:arnoldi, :dense_arnoldi, :dense_eigen] : [:subspace, :block_lanczos, :dense_block_lanczos, :dense_eigen]
const FACE_PROJECTOR = :lead_weighted
const PRE_STEPS = 40                    # part 1: steps with the first solver before the comparison (the environment of a run near its end)
const REPS = 3                          # part 1: repetitions per solver (the fastest counts)
const MINITER = 3                       # part 2: the settings of the octant in run_ctmrg.jl
const MAXITER = parse(Int, get(ENV, "CE_CHECK_MAXITER", "150"))
const TOL = 1e-7
const INIT = IS_COMPLEX ? :bp : :nishino_okunishi
const RAM_GIB = 3                       # the sliced contraction of m (nothing = unsliced)
const MACHINE = get(ENV, "CE_CHECK_MACHINE", "laptop")
const BLAS_THREADS = parse(Int, get(ENV, "CE_CHECK_BLAS", "4"))
# ======================================================================================================================

function O_and_M(PEPO, obs)
    @tensor O[-1 -2 -3 -4 -5 -6] := twist(PEPO, 2)[1 1; -1 -2 -3 -4 -5 -6]
    O = flip(permute(O, ((), (1, 2, 3, 4, 5, 6))), [4 5 6])
    @tensor M[-1 -2 -3 -4 -5 -6] := twist(PEPO, 2)[1 2; -1 -2 -3 -4 -5 -6] * obs[2; 1]
    M = flip(permute(M, ((), (1, 2, 3, 4, 5, 6))), [4 5 6])
    return O, M
end

octant(O, dims, solver) = CE.CTMRG3DOctant(O; Vv = ℂ^dims[1], Vbp = ℂ^dims[2], miniter = MINITER, maxiter = MAXITER, tol = TOL, init = INIT,
                                           face_projector = FACE_PROJECTOR, eigensolver = solver)

# smallest cosine of the principal angles between the column spaces of U and V (1 = the same space); for a complex O the columns are orthonormal without conjugation, so we first make them orthonormal
overlap(U, V) = minimum(svdvals(Matrix(qr(U).Q)' * Matrix(qr(V).Q)))

# Part 1: P_c of one step on the same environment
function part1(O, dims, β)
    env = octant(O, dims, SOLVERS[1])
    for _ in 1:PRE_STEPS
        CE.ctmrgstep(env)
    end
    χ, p, D = size(env.e, 1), size(env.e, 3), size(env.o, 1)
    nkeep = min(env.chi_env, χ * p * p * D)
    B = CE._octant_B(env.c, env.e, env.a)
    res = Dict{Tuple{Symbol, Bool}, Any}()
    for solver in [:dense_eigen; filter(!=(:dense_eigen), SOLVERS)], warm in (true, false)
        e2 = deepcopy(env)
        e2.eigensolver = solver
        warm || (e2.P = nothing)
        best, out, ncols = Inf, nothing, 0
        for _ in 1:REPS
            CE._octant_rho_columns[] = 0
            t = @elapsed out = CE._octant_top_eigvecs(e2, B, nkeep)
            best, ncols = min(best, t), CE._octant_rho_columns[]
        end
        res[(solver, warm)] = (; t = best, ncols, U = out[1], λ = out[2])
    end
    F = χ * p * p * D
    for warm in (true, false), solver in SOLVERS
        r, ref = res[(solver, warm)], res[(:dense_eigen, warm)]
        k = min(length(r.λ), length(ref.λ))
        dλ = maximum(abs.(r.λ[1:k] .- ref.λ[1:k])) / ref.λ[1]
        ov = size(r.U, 2) == size(ref.U, 2) ? overlap(ref.U, r.U) : NaN
        @printf("P1 %s β=%.4f F=%d %-20s %-5s time %8.3f s  products %6d (%.1f F)  max|Δλ|/λ1 %.1e  overlap %.12f  kept %d\n",
                string(dims), β, F, solver, warm ? "warm" : "cold", r.t, r.ncols, r.ncols / F, dλ, ov, size(r.U, 2))
        println(OUT[], join((1, dims..., D, β, F, solver, warm, r.t, r.ncols, dλ, ov, size(r.U, 2), "", "", ""), ","))
    end
    flush(stdout); flush(OUT[])
    return nothing
end

# Part 2: whole runs from the same cold start
function part2(O, Mobs, dims, β)
    for solver in SOLVERS
        env = octant(O, dims, solver)
        CE._octant_rho_columns[] = 0
        t = @elapsed (env, ϵs, _) = leading_boundary(env)
        ncols = CE._octant_rho_columns[]
        m = real(CE.contract_onesite_dispatch(env, Mobs, RAM_GIB; machine = MACHINE, plans = nothing) /
                 CE.contract_onesite_dispatch(env, O, RAM_GIB; machine = MACHINE, plans = nothing))
        @printf("P2 %s β=%.4f %-20s %4d it  ϵ %.1e  time %9.1f s (%.3f s/it)  products %8d  m %.10f\n", string(dims), β, solver, length(ϵs), ϵs[end], t,
                t / length(ϵs), ncols, m)
        println(OUT[], join((2, dims..., M.D_CE, β, "", solver, "", t, ncols, "", "", "", length(ϵs), ϵs[end], m), ","))
        flush(stdout); flush(OUT[])
    end
    return nothing
end

const OUT = Ref{IO}(stdout)

function main()
    BLAS.set_num_threads(BLAS_THREADS)
    outdir = normpath(joinpath(@__DIR__, "..", "..", "..", "..", "data", "checks", "check_ctmrg3d_eigensolvers", M.name))
    mkpath(outdir)
    # with the job id on Hortense, so two jobs that start at the same time do not write to the same file
    path = joinpath(outdir, Libc.strftime("%Y%m%d_%H%M", time()) * (haskey(ENV, "SLURM_JOB_ID") ? "_" * ENV["SLURM_JOB_ID"] : "") * ".csv")
    OUT[] = open(path, "w")
    println(OUT[], "part,chi_env,chi_peps,D,beta,F,solver,warm,time_s,products,dlambda_rel,overlap,kept,iterations,eps_last,m")
    @info "Results: $path (threads $(Threads.nthreads()), BLAS threads $(BLAS.get_num_threads()))"
    # the observable that gives the order parameter
    obs = model_observables(M)[M.kind in (:bose_hubbard, :xy_field) ? 2 : 1]
    PEPOs = load_pepos(MODEL, BETAS; version = :cube)
    # warm-up (compilation) at small dimensions; the Arnoldi method only starts above F = 200
    let (O, Mobs) = O_and_M(PEPOs[1], obs)
        for solver in SOLVERS
            env = CE.CTMRG3DOctant(O; Vv = ℂ^(IS_COMPLEX ? 6 : 4), Vbp = ℂ^(IS_COMPLEX ? 3 : 2), miniter = 1, maxiter = IS_COMPLEX ? 5 : 2, tol = TOL, init = INIT, eigensolver = solver)
            leading_boundary(env)
        end
        CE.contract_onesite_dispatch(octant(O, (4, 2), SOLVERS[1]), Mobs, RAM_GIB; machine = MACHINE, plans = nothing)
    end
    for dims in DIMS, (β, PEPO) in zip(BETAS, PEPOs)
        O, Mobs = O_and_M(PEPO, obs)
        1 in PARTS && part1(O, dims, β)
        2 in PARTS && part2(O, Mobs, dims, β)
    end
    close(OUT[])
    return nothing
end

main()
