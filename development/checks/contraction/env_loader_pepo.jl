# The real environment of check_contraction_environment.jl for any bond dimensions (chi_env, chi_peps, D): a CTMRG3D environment of the PEPO of the classical Ising model at β = BETA, after ENV_ITERS iterations from a random start.
# It is not converged on purpose, because the time of the contraction depends on the shapes of the tensors and not on their values; it is built once per set and saved in data/checks/contraction/check_contraction_environment/envs.

using TensorKit, TensorOperations, MPSKit, JLD2
using MatrixAlgebraKit: truncrank
using ClusterExpansions

include(joinpath(@__DIR__, "..", "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "pepos.jl"))

# ---------------- settings ----------------
const ENV_BETA = 0.21            # β of the PEPO (tfim_g0_D<D>; D = 2 is the exact PEPO, the others need their PEPO file)
const ENV_ITERS = 2              # CTMRG3D iterations from the random start
const ENV_SEED = 1               # seed of the random start
const ENV_DIR = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "checks", "contraction", "check_contraction_environment", "envs"))
# ------------------------------------------

# e.g. env_χenv_χpeps_D_beta0.21_iters2.jld2
env_cache_file(dims) = joinpath(ENV_DIR, "env_$(dims[1])_$(dims[2])_$(dims[3])_beta$(ENV_BETA)_iters$(ENV_ITERS).jld2")

function onesite_load_env(dims)
    chienv, chipeps, D = Int.(Tuple(dims))
    path = env_cache_file((chienv, chipeps, D))
    
    # Check if the file for that specific real env already exists (jobs that run at the same time wait for each other):
    mkpath(ENV_DIR)
    with_file_lock(path) do
        isfile(path) && return
        # O[(UP, NORTH, EAST, DOWN, SOUTH, WEST)], all arrows ingoing, as expectation_value gives it to CTMRG3D
        PEPO = only(load_pepos("tfim_g0_D$D", [ENV_BETA]))
        @tensor O[-1 -2 -3 -4 -5 -6] := twist(PEPO, 2)[1 1; -1 -2 -3 -4 -5 -6]
        O = flip(permute(O, ((), (1, 2, 3, 4, 5, 6))), [4 5 6])
        
        # perform 2 CTMRG3D iterations
        t0 = time()
        env = CTMRG3D(O; trunc_env = truncrank(chienv), trunc_bpeps = truncrank(chipeps), Vbp = ℂ^chipeps, Vv = ℂ^chienv,
                      miniter = ENV_ITERS, maxiter = ENV_ITERS, tol = 0.0, verbosity = 0, init = :random, init_seed = ENV_SEED)
        env, = MPSKit.leading_boundary(env)
        # Save tensors as plain arrays (as in pepos.jl)
        jldsave(path; C = pack_tensor.(env.C), E = pack_tensor.(env.E), A = pack_tensor.(env.A), M = pack_tensor(O))
        println(stderr, "real environment ($chienv, $chipeps, $D): $ENV_ITERS CTMRG3D iterations in $(round(time() - t0; digits = 1)) s, saved to $path")
    end

    # Load and return the tensors, we use for M, simply O (because same shape)
    f = JLD2.load(path)
    unp(v) = [unpack_tensor(p) for p in v]
    return (; C = unp(f["C"]), E = unp(f["E"]), A = unp(f["A"])), unpack_tensor(f["M"])
end
