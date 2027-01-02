# Does the random environment of the benchmark give the same times as a real one? We time a few plans with the environment of the Ising model (env_loader_pepo.jl).
# The times with the random environment are those of benchmark_contract_onesite.jl, from the same job.

const BENCH_CHECK = (; script = "check_contraction_environment", env_loader = joinpath(@__DIR__, "env_loader_pepo.jl"), dims = [(8, 4, 3), (12, 5, 3), (16, 5, 3)], sources = ["current", "ome-sc", "ome-sc-mincuts"])
include(joinpath(@__DIR__, "..", "..", "contraction_plans", "benchmark_contract_onesite.jl"))
