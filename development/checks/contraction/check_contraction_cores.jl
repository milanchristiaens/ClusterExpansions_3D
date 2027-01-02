# How much faster is the contraction of the observables on more cores? We time the current tree for a low RAM budget (5 GiB, as the CTMRG3D runs) and a high one (29 GiB, the memory of 16 cores),
# because with more memory we need fewer slices, and the larger tensors of a slice can use more cores. One process uses one number of cores; the job starts it for each of them.

const BENCH_CHECK = (; script = "check_contraction_cores", rams = [5, 29], dims = [(12, 5, 3), (16, 5, 3)], sources = ["current"], seed = 0, reps = 2, in_plan_file = false, add_current = true)
include(joinpath(@__DIR__, "..", "..", "contraction_plans", "benchmark_contract_onesite.jl"))
