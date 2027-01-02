# The cluster expansion of one time step e^{-Δβ H} up to clusters of P sites, without a PEPO: the operator itself on a small piece of the lattice, as a matrix in the σᶻ basis.
# A sum over connected pieces (the numerical linked-cluster expansion) then gives the same quantities on the infinite lattice, so nothing has to be cut or contracted.
# H = -J Σ σᶻσᶻ - gJ Σ σˣ, so everything only depends on the graph of the sites and their bonds.

using LinearAlgebra, GenericLinearAlgebra

const Site = NTuple{3, Int}
# A piece of the lattice: the number of sites and for every site its neighbours as the bits of an integer. A set of sites is also an integer
struct Graph
    n::Int
    adj::Vector{UInt32}
end
bit(i) = UInt32(1) << (i - 1)
nsites(set) = count_ones(set)
lowest(set) = trailing_zeros(set) + 1
members(set) = [i for i in 1:32 if set & bit(i) != 0]
function Graph(sites::AbstractVector{Site})
    neighbours(a, b) = sum(abs.(a .- b)) == 1
    return Graph(length(sites), [reduce(|, (bit(j) for j in eachindex(sites) if neighbours(sites[i], sites[j])); init = UInt32(0)) for i in eachindex(sites)])
end
full(g::Graph) = UInt32(1) << g.n - UInt32(1)

# ----------------------------------------------------------------------------------------------------------------------
# The connected sets of sites
# ----------------------------------------------------------------------------------------------------------------------
# all connected sets of g with at most maxsites sites
function connected_sets(g::Graph, maxsites)
    found = Set{UInt32}(bit(i) for i in 1:g.n)
    last = collect(found)
    for _ in 2:min(maxsites, g.n)
        next = Set{UInt32}()
        for s in last, i in members(s), j in members(g.adj[i] & ~s)
            push!(next, s | bit(j))
        end
        union!(found, next)
        last = collect(next)
    end
    return sort!(collect(found); by = s -> (nsites(s), s))
end
# every connected shape of N = 1, 2, ..., Nmax sites on the lattice in dim = 2 or 3 dimensions, up to translations
function lattice_shapes(dim, Nmax)
    directions = [Site(ntuple(k -> k == d ? s : 0, 3)) for d in 1:dim for s in (1, -1)]
    shift(c) = (low = ntuple(k -> minimum(s[k] for s in c), 3); sort!([s .- low for s in c]))
    shapes = [Set([[(0, 0, 0)]])]
    for _ in 2:Nmax
        next = Set{Vector{Site}}()
        for c in shapes[end], s in c, d in directions
            t = s .+ d
            t in c || push!(next, shift([c; [t]]))
        end
        push!(shapes, next)
    end
    return shapes
end
# the same value for every numbering of the sites: the numbers of walks between all pairs of sites
function graph_key(g::Graph)
    A = [Int(g.adj[i] & bit(j) != 0) for i in 1:g.n, j in 1:g.n]
    walks = accumulate((X, _) -> X * A, 1:8; init = Matrix{Int}(I, g.n, g.n))
    rows = [sort!([ntuple(k -> walks[k][i, j], 8) for j in 1:g.n]) for i in 1:g.n]
    return hash(sort!(collect(zip([ntuple(k -> walks[k][i, i], 8) for i in 1:g.n], rows))), UInt(g.n))
end
function subgraph(g::Graph, set)
    m = members(set)
    return Graph(length(m), [reduce(|, (bit(b) for (b, j) in enumerate(m) if g.adj[i] & bit(j) != 0); init = UInt32(0)) for i in m])
end

# ----------------------------------------------------------------------------------------------------------------------
# Operators on a set of sites: a matrix in which the k-th site of the set is the k-th bit of the row and the column
# ----------------------------------------------------------------------------------------------------------------------
function hamiltonian(g::Graph; J, gx, T = Float64)
    H = zeros(T, 2^g.n, 2^g.n)
    for a in 0:(2^g.n - 1)
        spin(i) = iszero(a >> (i - 1) & 1) ? 1 : -1
        H[a + 1, a + 1] = -J * sum((spin(i) * spin(j) for i in 1:g.n for j in members(g.adj[i]) if j > i); init = 0)
        for i in 1:g.n
            H[a + 1, xor(a, 1 << (i - 1)) + 1] -= gx * J
        end
    end
    return H
end
exp_symmetric(H, β) = (F = eigen(Symmetric(H)); F.vectors * Diagonal(exp.(-β .* F.values)) * F.vectors')

# for every row of an operator on set: the row of the part on the sites of part
function part_rows(set, part)
    k = [i - 1 for (i, s) in enumerate(members(set)) if part & bit(s) != 0]
    return [1 + sum((Int(a >> k[b] & 1) << (b - 1) for b in eachindex(k)); init = 0) for a in 0:(2^nsites(set) - 1)]
end
# E += factor · A ⊗ B with A on the sites of part and B on the others of set
function add_product!(E, set, A, part, B; factor = 1.0)
    ra, rb = part_rows(set, part), part_rows(set, set & ~part)
    @inbounds for j in axes(E, 2)
        ja, jb = ra[j], rb[j]
        @simd for i in axes(E, 1)
            E[i, j] += factor * A[ra[i], ja] * B[rb[i], jb]
        end
    end
    return E
end

# ----------------------------------------------------------------------------------------------------------------------
# The cluster expansion
# ----------------------------------------------------------------------------------------------------------------------
# An operator on a set of sites is the sum over all ways to divide the set into connected clusters, of the product of their connected parts. So the connected part of a cluster is the operator
# on it minus all products of smaller parts. whole(s) gives the operator on the set s: e^{-Δβ H} itself, or the network of the tensors of a PEPO
function connected_parts(sets, whole)
    parts = Dict{UInt32, Matrix{Float64}}()
    from = [UInt32[] for _ in 1:32]
    for s in sets
        R = copy(whole(s))
        for c in from[lowest(s)]
            c & ~s == 0 && add_product!(R, s, parts[c], c, whole(s & ~c); factor = -1.0)
        end
        parts[s] = R
        push!(from[lowest(s)], s)
    end
    return parts
end
function exact_clusters(g::Graph, sets, Δβ; J, gx)
    exps = Dict{UInt32, Matrix{Float64}}(UInt32(0) => ones(1, 1))
    return connected_parts(sets, s -> get!(() -> exp_symmetric(hamiltonian(subgraph(g, s); J, gx), Δβ), exps, s))
end

# ----------------------------------------------------------------------------------------------------------------------
# The tensors of the PEPO. A bond has a level: 0 (dimension 1) between two clusters, and l (dimension 4^l) when the smaller part of the tree behind it is l sites deep.
# A site tensor t[a, k₁, k₂, ...] (a: the row and the column of the site) belongs to the levels of its bonds, and is symmetric, so the key is the sorted list of the levels above 0.
# The bond matrix is diagonal with signs, metric[l]. A loop has no tensors here: on clusters up to P sites we take its exact operator
# ----------------------------------------------------------------------------------------------------------------------
const Key = Vector{Int}
struct Tensors{T}
    sites::Dict{Key, Array{T}}
    metric::Vector{Vector{T}}
end
# the keys that a tree of N sites needs for the first time, for at most z bonds per site: the site with arms of these lengths. The longest arm is at most one longer than the second one
new_keys(N, z) = [k for n in 1:z for k in keys_of(N - 1, n, N) if k[1] <= (n > 1 ? k[2] : 0) + 1]
keys_of(total, n, largest) = n == 0 ? (total == 0 ? [Key()] : Key[]) : [[l; k] for l in min(largest, total):-1:1 for k in keys_of(total - l, n - 1, l)]
# this tree: the site 1 and its arms one after another, the site next to 1 first. Returns the graph and the sites of every arm
function star(key)
    bonds, arms, n = Tuple{Int, Int}[], Vector{Int}[], 1
    for l in key
        push!(arms, collect((n + 1):(n + l)))
        push!(bonds, (1, n + 1))
        append!(bonds, [(k, k + 1) for k in (n + 1):(n + l - 1)])
        n += l
    end
    adj = zeros(UInt32, n)
    for (i, j) in bonds
        adj[i] |= bit(j)
        adj[j] |= bit(i)
    end
    return Graph(n, adj), arms
end
# a matrix on n sites <-> a tensor with the pair (row, column) of every site
pair_index(n) = [1 + sum(((a >> (k - 1)) & 1 + 2 * ((b >> (k - 1)) & 1)) * 4^(k - 1) for k in 1:n) for a in 0:(2^n - 1), b in 0:(2^n - 1)]
to_pairs(M) = (n = trailing_zeros(size(M, 1)); t = similar(M, 4^n); t[vec(pair_index(n))] = vec(M); t)
from_pairs(t) = (n = trailing_zeros(length(t)) ÷ 2; reshape(vec(t)[pair_index(n)], 2^n, 2^n))

# The operator of the network on the graph g, with the sum over the levels of all bonds: site by site, for every choice of the levels of the bonds that are still open
function network(g::Graph, t::Tensors{T}) where {T}
    levels = 0:length(t.metric)
    states = Dict(Key() => ones(T, 1, 1))                       # levels of the open bonds => [the pairs of the sites so far; the open bonds]
    open = Tuple{Int, Int}[]
    for i in 1:g.n
        closing = [k for (k, (_, j)) in enumerate(open) if j == i]
        staying = setdiff(eachindex(open), closing)
        later = [j for j in members(g.adj[i]) if j > i]
        next = Dict{Key, Matrix{T}}()
        for (ls, S) in states
            dims = 4 .^ ls
            # the closing bonds last, with their metric
            X = reshape(S, size(S, 1), dims...)
            X = permutedims(X, (1, (1 .+ staying)..., (1 .+ closing)...))
            for (c, k) in enumerate(closing)
                ls[k] == 0 && continue
                X = X .* reshape(t.metric[ls[k]], ntuple(d -> d == 1 + length(staying) + c ? length(t.metric[ls[k]]) : 1, ndims(X)))
            end
            X = reshape(X, :, prod(dims[closing]; init = 1))
            for new in Iterators.product(ntuple(_ -> levels, length(later))...)
                all_levels = [ls[closing]; new...]
                order = sortperm(all_levels; rev = true)
                key = filter(>(0), all_levels[order])
                haskey(t.sites, key) || continue
                # the legs of the tensor in the order closing, new; a level 0 has dimension 1
                A = t.sites[key]
                A = reshape(A, 4, (4 .^ all_levels[order])...)
                A = permutedims(A, (1 .+ invperm(order)[1:length(closing)]..., 1, 1 .+ invperm(order)[(length(closing) + 1):end]...))
                Y = X * reshape(A, size(X, 2), :)
                rest = prod(dims[staying]; init = 1)
                Y = reshape(permutedims(reshape(Y, size(S, 1), rest, 4, :), (1, 3, 2, 4)), 4 * size(S, 1), :)
                now = [ls[staying]; new...]
                haskey(next, now) ? (next[now] .+= Y) : (next[now] = Y)
            end
        end
        states = next
        open = [open[staying]; [(i, j) for j in later]]
    end
    return from_pairs(states[Key()])
end

# e^{-Δβ H} on the tree of a key in BigFloat. The eigenvalues and eigenvectors of H are the same for every Δβ, so we keep them
const TREE_EIGEN = Dict{Any, Any}()
function exp_tree(g, key, Δβ; J, gx)
    F = get!(() -> eigen(Hermitian(hamiltonian(g; J, gx, T = BigFloat))), TREE_EIGEN, (key, J, gx))
    return (F.vectors .* transpose(exp.(-big(Δβ) .* F.values))) * F.vectors'
end
# The tensors of the PEPO with all trees up to P sites, for every P up to Pmax, and at most z bonds per site. Each one follows from the operator that is still missing on its smallest tree,
# with the inverse of the arms
function pepo_tensors(Pmax, z, Δβ; J, gx)
    setprecision(BigFloat, 256) do
        t = Tensors(Dict{Key, Array{BigFloat}}(Key() => to_pairs(exp_tree(Graph(1, [0x0]), Key(), Δβ; J, gx))), Vector{BigFloat}[])
        arms = Matrix{BigFloat}[]                               # arms[l][the pairs of its sites, the site next to the bond first; the bond], with the metric of the bond
        inverses = Matrix{BigFloat}[]
        small() = Tensors(Dict{Key, Array{Float64}}(k => Float64.(x) for (k, x) in t.sites), [Float64.(m) for m in t.metric])
        all_P = Dict{Int, Tensors{Float64}}()
        for N in 2:Pmax
            foreach(key -> new_tensor!(t, arms, inverses, N, key, Δβ; J, gx), new_keys(N, z))
            all_P[N] = small()
        end
        return all_P
    end
end
function new_tensor!(t, arms, inverses, N, key, Δβ; J, gx)
    l = key[1]
    g, sites = star(key)
    missing_part = to_pairs(exp_tree(g, key, Δβ; J, gx) - network(g, t))
    if l > length(t.metric)
        # two new tensors, with a new bond between the site 1 and the first site of its longest arm: a symmetric matrix between the two halves of a line
        half = l == 1 ? [1] : [1; sites[2]]
        M = permutedims(reshape(missing_part, ntuple(_ -> 4, N)), (half..., sites[1]...))
        M = reshape(M, 4^l, 4^l)
        if l > 1
            K = kron(inverses[l - 1], Matrix{BigFloat}(I, 4, 4))
            M = K * M * transpose(K)
        end
        F = eigen(Hermitian((M + M') / 2))
        x = F.vectors * Diagonal(sqrt.(abs.(F.values)))  # [(a, the bond of the arm); the new bond]
        push!(t.metric, sign.(F.values))
        t.sites[key] = l == 1 ? x : permutedims(reshape(x, 4, 4^(l - 1), 4^l), (1, 3, 2))
        A = l == 1 ? x : reshape(permutedims(reshape(reshape(permutedims(reshape(x, 4, 4^(l - 1), 4^l), (1, 3, 2)), :, 4^(l - 1)) * transpose(arms[l - 1]), 4, 4^l, 4^(l - 1)), (1, 3, 2)), 4^l, 4^l)
        push!(arms, A * Diagonal(t.metric[l]))
        push!(inverses, inv(arms[l]))
    else
        X = reshape(missing_part, 4, :)                 # the arms come one after another
        for (k, s) in enumerate(sites)
            # the first arm is always the next one: we replace it by its bond and put this one last
            X = reshape(X, 4, 4^length(s), :)
            X = reshape(permutedims(X, (1, 3, 2)), :, 4^length(s)) * transpose(inverses[length(s)])
        end
        t.sites[key] = reshape(X, 4, (4 .^ key)...)
    end
    return t
end

# The operator of one time step on the whole graph, for the PEPO with the tensors t: its network, but with the exact operator on every cluster up to P sites.
# exact: the connected parts of e^{-Δβ H} on the sets up to P sites
function step_operator(g::Graph, sets, P, exact, t)
    nets = Dict{UInt32, Matrix{Float64}}(UInt32(0) => ones(1, 1))
    parts = connected_parts(sets, s -> get!(() -> network(subgraph(g, s), t), nets, s))
    from = [UInt32[] for _ in 1:g.n]
    foreach(s -> push!(from[lowest(s)], s), sets)
    done = Dict{UInt32, Matrix{Float64}}(UInt32(0) => ones(1, 1))
    function operator(set)
        return get!(done, set) do
            E = zeros(2^nsites(set), 2^nsites(set))
            for c in from[lowest(set)]
                c & ~set == 0 && add_product!(E, set, nsites(c) <= P ? exact[c] : parts[c], c, operator(set & ~c))
            end
            E
        end
    end
    return operator(full(g))
end

# ----------------------------------------------------------------------------------------------------------------------
# The quantities of U^n = e^{-β H}: -log Tr / β, Σ ⟨σˣ⟩ and Σ ⟨σᶻσᶻ⟩ over the sites and the bonds of the graph
# ----------------------------------------------------------------------------------------------------------------------
function quantities(g::Graph, ρ, logscale, β)
    Z = tr(ρ)
    sx = sum(ρ[a + 1, xor(a, 1 << (i - 1)) + 1] for i in 1:g.n for a in 0:(2^g.n - 1))
    zz = sum(ρ[a + 1, a + 1] * sum((iszero((a >> (i - 1) ⊻ a >> (j - 1)) & 1) ? 1 : -1 for i in 1:g.n for j in members(g.adj[i]) if j > i); init = 0) for a in 0:(2^g.n - 1))
    return [-(log(Z) + logscale) / β, sx / Z, zz / Z]
end
function power_quantities(g::Graph, U, n, β)
    scale = opnorm(U, 1)
    return quantities(g, (U ./ scale)^n, n * log(scale), β)
end
function exact_quantities(g::Graph, β; J, gx)
    F = eigen(Symmetric(hamiltonian(g; J, gx)))
    w = exp.(-β .* (F.values .- F.values[1]))
    return quantities(g, F.vectors * Diagonal(w) * F.vectors', -β * F.values[1], β)
end
