# Is the reuse allocator faster than the manual one for the contraction of the observables? We time all plans of the benchmark with the manual allocator.
# The times with the reuse allocator are those of benchmark_contract_onesite.jl, from the same job.

const BENCH_CHECK = (; script = "check_contraction_allocators", allocators = ["manual"])
include(joinpath(@__DIR__, "..", "..", "contraction_plans", "benchmark_contract_onesite.jl"))
