# The RAM budget (GiB) of the contraction of the observables in a Hortense job on this number of cores: two thirds of the memory of the job (1.86 GiB per core), because the other tensors and Julia
# need the rest. 4 cores: 5 GiB, 5 cores: 6, 16 cores: 20, 64 cores: 80.
job_ram_gib(cores) = round(Int, 0.67 * 1.86 * cores)
