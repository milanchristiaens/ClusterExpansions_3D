# Do we need clusters of more than P = 3 sites, or is a smaller time step with the extrapolation to Δβ = 0 as good? We calculate the error of the cluster expansion alone, for every P and Δβ:
# the complete time evolution without a cut, against the exact e^{-βH}. For P = 2 and 3 this is the PEPO of our runs. For a higher P it has the same kind of tensors for all trees up to P sites,
# and the exact operator on every cluster with a loop up to P sites, so without the error of the fit of a loop by a ring of tensors.
# Parts: infinite (the lattice in 2D and 3D, by the sum over all connected pieces of at most N sites), patches (small open pieces), package (the time to make the PEPO and to do one time step in 2D).

using ClusterExpansions, TensorKit, LinearAlgebra, Printf, Statistics
include(joinpath(@__DIR__, "..", "..", "tools", "runs", "run_tools.jl"))
include(joinpath(@__DIR__, "linked_clusters.jl"))

# ======================================================================================================================
# Settings
# ======================================================================================================================
const PARTS = split(get(ENV, "CE_PARTS", "patches+infinite+package"), '+')
const J, GX = 1.0, parse(Float64, get(ENV, "CE_G", "4.5"))
const STEPS = [1, 2, 4, 8, 16, 32, 64]                                                # the number of time steps of the evolution to β
# lattice => (dimension, the largest pieces N, the values of P, the values of β)
const INFINITE = ["2D" => (2, parse(Int, get(ENV, "CE_NMAX_2D", "8")), 2:7, [0.2, 0.4]),
                  "3D" => (3, parse(Int, get(ENV, "CE_NMAX_3D", "7")), 2:7, [0.2, 0.3])]
const PATCHES = ["2x3x1", "3x3x1", "2x2x2"]
const PATCH_BETAS = [0.1, 0.2, 0.4]
# the PEPO of the package: (P, bond dimension of the square of four sites), the time steps, and the bond dimension of ρ in the timed step
const PACKAGE = [(2, 4), (3, 4), (4, 4), (4, 5), (5, 4), (5, 5)]
const PACKAGE_DBETAS = [0.2, 0.1]
const D_STEP = 8
# ======================================================================================================================
const RUN = get(ENV, "CE_RUN", Libc.strftime("%Y%m%d_%H%M", time()))
const PATH = joinpath(DATA_DIR, "checks", "cluster_expansion", RESULTS_NAME)
# f = -log Z / β, sx and zz (the sum of the bonds) per site: the exact value, the error, and the part of the error that the largest pieces give
const HEADER = "run,part,lattice,g,beta,P,loop_dim,steps,dbeta,nmax,f,f_error,f_last,sx,sx_error,sx_last,zz,zz_error,zz_last,D_layer,build_s,step_s,loop_error,cores"
const KEY = ("part", "lattice", "g", "beta", "P", "loop_dim", "steps", "dbeta")
function save_row(; row...)
    names = Symbol.(split(HEADER, ','))
    line = join((csv_field(get(row, c, c === :run ? RUN : c === :g ? GX : c === :cores ? Threads.nthreads() : missing)) for c in names), ",")
    put_rows(PATH, HEADER, [line]; key = KEY)
end
function save_errors(part, lattice, β, P, n, nmax, exact, err, last)
    q(k) = (exact[k], err[k], last === missing ? missing : last[k])
    (f, fe, fl), (sx, se, sl), (zz, ze, zl) = q(1), q(2), q(3)
    save_row(; part, lattice, beta = β, P, steps = n, dbeta = β / n, nmax, f, f_error = fe, f_last = fl, sx, sx_error = se, sx_last = sl, zz, zz_error = ze, zz_last = zl)
    @printf("  %s %s β %.2f P %d Δβ %.5f: error of f %.2e, σˣ %.2e, σᶻσᶻ %.2e\n", part, lattice, β, P, β / n, fe, se, ze)
    flush(stdout)
end

# The quantities of the evolution on one graph for every P: a matrix [quantity, P]. tensors[P]: those of the PEPO of one time step
function evolved_quantities(g, Ps, β, n, tensors)
    sets = connected_sets(g, g.n)
    exact = exact_clusters(g, [s for s in sets if nsites(s) <= maximum(Ps)], β / n; J, gx = GX)
    return reduce(hcat, (power_quantities(g, step_operator(g, sets, P, exact, tensors[P]), n, β) for P in Ps))
end

# ----------------------------------------------------------------------------------------------------------------------
# The infinite lattice. A quantity per site is the sum over all connected pieces of its weight: its value on the piece minus the weights of all smaller pieces in it.
# The weight of a piece with at most P sites has no error, so the error starts at P + 1 sites
# ----------------------------------------------------------------------------------------------------------------------
function infinite(lattice, dim, nmax, Ps, βs)
    t = @elapsed begin
        # pieces with the same graph have the same weight: one of each, and how many there are
        graphs, count, class = Graph[], Int[], Dict{UInt, Int}()
        for shapes in lattice_shapes(dim, nmax), sites in shapes
            g = Graph(sites)
            k = get!(class, graph_key(g)) do
                push!(graphs, g)
                push!(count, 0)
                length(graphs)
            end
            count[k] += 1
        end
        inside = map(graphs) do g
            parts = Dict{Int, Int}()
            for s in connected_sets(g, g.n - 1)
                nsites(s) < g.n || continue
                k = class[graph_key(subgraph(g, s))]
                parts[k] = get(parts, k, 0) + 1
            end
            parts
        end
    end
    @printf("%s: %d pieces up to %d sites, %d different graphs, %.0f s\n", lattice, sum(count), nmax, length(graphs), t)
    flush(stdout)
    Ps = [P for P in Ps if P <= nmax - 2]                                             # at least two sizes that give an error
    function total(values)
        weights = similar(values)
        for k in eachindex(graphs)
            weights[k] = values[k] - sum((m * weights[j] for (j, m) in inside[k]); init = zero(values[k]))
        end
        of_size(N) = sum(count[k] * weights[k] for k in eachindex(graphs) if graphs[k].n == N)
        return sum(of_size, 1:nmax), of_size(nmax)
    end
    for β in βs
        exact = [exact_quantities(g, β; J, gx = GX) for g in graphs]
        value, _ = total(exact)
        for n in STEPS
            tensors = pepo_tensors(maximum(Ps), 2dim, β / n; J, gx = GX)
            errors = Vector{Matrix{Float64}}(undef, length(graphs))
            # the large graphs first, every thread takes the next one
            todo = Threads.Atomic{Int}(length(graphs))
            @sync for _ in 1:Threads.nthreads()
                Threads.@spawn while (k = Threads.atomic_sub!(todo, 1)) > 0
                    errors[k] = graphs[k].n <= minimum(Ps) ? zeros(3, length(Ps)) : evolved_quantities(graphs[k], Ps, β, n, tensors) .- exact[k]
                end
            end
            err, last = total(errors)
            foreach(((i, P),) -> save_errors("infinite", lattice, β, P, n, nmax, value, err[:, i], last[:, i]), enumerate(Ps))
            GC.gc()
        end
    end
end

# ----------------------------------------------------------------------------------------------------------------------
# Small open pieces, where the reference is exact
# ----------------------------------------------------------------------------------------------------------------------
patch_sites(name) = (d = parse.(Int, split(name, 'x')); sort!([Site((x, y, z)) for x in 1:d[1] for y in 1:d[2] for z in 1:d[3]]))
function patch(name, βs)
    g = Graph(patch_sites(name))
    Ps, z = 2:min(7, g.n - 1), maximum(count_ones, g.adj)
    for β in βs, n in STEPS
        exact = exact_quantities(g, β; J, gx = GX) ./ g.n
        values = evolved_quantities(g, Ps, β, n, pepo_tensors(maximum(Ps), z, β / n; J, gx = GX)) ./ g.n
        foreach(((i, P),) -> save_errors("patch", name, β, P, n, g.n, exact, values[:, i] .- exact, missing), enumerate(Ps))
    end
end

# ----------------------------------------------------------------------------------------------------------------------
# The PEPO of the package in 2D: its error on six sites, the time to make it, and the time of one step of the evolution on the infinite lattice
# ----------------------------------------------------------------------------------------------------------------------
function package(P, loop_dim, Δβ)
    ce = ising_operators(J, GX, 0.0; T = BigFloat, p = P, loop_space = ℂ^loop_dim)
    expand(p) = ClusterExpansions.clusterexpansion(ce.T, p, Δβ, ce.twosite_op, ce.onesite_op; spaces = ce.spaces, verbosity = 0, symmetry = nothing)[1]
    expand(2)
    build = @elapsed PEPO = expand(P)
    small = Dict(k => TensorMap(Float64.(convert(Array, t)), space(t)) for (k, t) in PEPO)
    # the PEPO on a piece of 2 x ny sites, as a matrix
    function operator(ny)
        c = ClusterExpansions.Cluster([(x, y) for x in 0:1 for y in 0:(ny - 1)])
        return reshape(convert(Array, ClusterExpansions.contract_PEPO(Float64, c, small, ce.spaces)), 4^ny, 4^ny)
    end
    # the square of four sites is exact when the fit of its ring is: what is left, relative to what the ring has to give
    square = Graph(patch_sites("2x2x1"))
    loop_error = P < 4 ? missing : norm(operator(2) - exp_symmetric(hamiltonian(square; J, gx = GX), Δβ)) / norm(exact_clusters(square, connected_sets(square, 4), Δβ; J, gx = GX)[0xf])
    layer = evolution_operator(ce, Δβ; T_conv = Float64)
    alg = NoEnvTruncation(truncrank(D_STEP))
    ρ = first(approximate_state((layer, layer), alg))
    step(ρ) = first(approximate_state((ρ / norm(ρ), layer), alg))
    for _ in 1:3
        ρ = step(ρ)
    end
    seconds = median([@elapsed(ρ = step(ρ)) for _ in 1:5])
    g = Graph(patch_sites("2x3x1"))
    exact = exact_quantities(g, Δβ; J, gx = GX) ./ 6
    err = power_quantities(g, operator(3), 1, Δβ) ./ 6 .- exact
    save_row(; part = "package", lattice = "2x3x1", beta = Δβ, P, loop_dim, steps = 1, dbeta = Δβ, nmax = 6, f = exact[1], f_error = err[1], sx = exact[2], sx_error = err[2], zz = exact[3], zz_error = err[3],
             D_layer = dim(domain(layer)[1]), build_s = build, step_s = seconds, loop_error)
    @printf("  package P %d, loop %d, Δβ %.3f: bond dimension %d, made in %.0f s, one step %.3f s, error of the square %s, error of f on 2 x 3 sites %.1e\n", P, loop_dim, Δβ,
            dim(domain(layer)[1]), build, seconds, string(loop_error), err[1])
    flush(stdout)
end

# ----------------------------------------------------------------------------------------------------------------------
BLAS.set_num_threads(1)
for part in PARTS
    t = @elapsed if part == "infinite"
        foreach(((lattice, s),) -> infinite(lattice, s...), INFINITE)
    elseif part == "patches"
        foreach(name -> patch(name, PATCH_BETAS), PATCHES)
    elseif part == "package"
        BLAS.set_num_threads(Threads.nthreads())
        for (P, loop_dim) in PACKAGE, Δβ in PACKAGE_DBETAS
            package(P, loop_dim, Δβ)
        end
    else
        error("CE_PARTS: $part is not infinite, patches or package")
    end
    @printf("%s: %.0f s, %s\n", part, t, memory_note())
end
println("saved ", PATH)
