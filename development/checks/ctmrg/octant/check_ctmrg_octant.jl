# Check of one step of CTMRG3DOctant on a random O with the full cube symmetry. The step must keep the cube symmetry of the environment, and without truncation it must
# equal one full iteration (six updates) of the CTMRG3D with 27 tensors. Prints numbers and what they should be.

using ClusterExpansions, TensorKit, MPSKit, LinearAlgebra, Random, Printf
const CE = ClusterExpansions

# ---------------- settings ----------------
const RAM_GIB = 5                   # RAM budget (GiB) of the sliced contractions (the 5×5×5 cube at (16, 4, 2) needs about 34 GiB unsliced)
# ------------------------------------------

println("===== One step of CTMRG3DOctant =====")
# a random O with the full cube symmetry (48 permutations of the legs U N E D S W)
function ohgroup()
    gens = [(2,1,3,5,4,6), (3,2,1,6,5,4), (1,3,2,4,6,5), (4,5,6,1,2,3), (4,2,3,1,5,6)]
    G = Set([Tuple(1:6)]); frontier = collect(G)
    # Compose k[i] = g[h[i]] untill nothing news appears
    while !isempty(frontier)
        new = []
        for g in frontier, h in gens
            k = Tuple(g[h[i]] for i in 1:6)
            k in G || (push!(G, k); push!(new, k))
        end
        frontier = new
    end
    return collect(G)
end

# Construct random o by averaging over all Oh group elements
G = ohgroup(); D = 2
Random.seed!(3)
o = randn(D, D, D, D, D, D); o = sum(permutedims(o, g) for g in G) / length(G)
# Construct random observable m
S1 = randn(D, D); S2 = randn(D, D)
@tensor m[u, n, e, d, s, w] := S1[u, u2] * S2[e, e2] * o[u2, n, e2, d, s, w]     # some observable (not proportional to O)
spaceO = space(CE.CTMRG3D(TensorMap(o, one(ℂ^1) ← ℂ^D ⊗ ℂ^D ⊗ ℂ^D ⊗ ℂ^D ⊗ ℂ^D ⊗ ℂ^D); Vv = ℂ^1, Vbp = ℂ^1).O)
Ot, Mt = TensorMap(o, spaceO), TensorMap(m, spaceO)
# Helper function for obs
mval27(env27) = CE.contract_onesite_auto(env27, Mt; ram_gib = RAM_GIB) / CE.contract_onesite_auto(env27, Ot; ram_gib = RAM_GIB)
# Define random initial :nishino_okunishi octant env
oct = CTMRG3DOctant(Ot; Vv = ℂ^16, Vbp = ℂ^4, init = :nishino_okunishi, init_seed = 5)
# Copy single CEA into 8 C's 12 E's and 6 A's
start27 = CE.expand_to_ctmrg3d(oct)

function symmetry_errors(env)
    c, e, a = env.c, env.e, env.a
    sym = (norm(permutedims(c, (2,3,1)) - c) / norm(c), norm(permutedims(e, (2,1,4,3)) - e) / norm(e), norm(permutedims(a, (1,3,4,5,2)) - a) / norm(a))
    e27 = CE.expand_to_ctmrg3d(env)
    rot = map((CE.rot_ud_90, CE.rot_ns_90, CE.rot_we_90)) do r
        f = deepcopy(e27); r(f)
        maximum([maximum(norm(f.C[i] - e27.C[i]) for i in 1:8), maximum(norm(f.E[i] - e27.E[i]) for i in 1:12), maximum(norm(f.A[i] - e27.A[i]) for i in 1:6)])
    end
    return sym, rot
end
CE.ctmrgstep(oct)      # one octant step: F = 2·2·2·2 = 16 = χenv, p·D = 4 = χpeps, so nothing is truncated
sym, rot = symmetry_errors(oct)
println("  (1) after one step: symmetry errors of c (C3), e (C2), a (C4): ", sym, "; 27-tensor copy under rot_ud_90, rot_ns_90, rot_we_90: ", rot, " (expected ≈ 1e-16)")

# Now compare octant obs with reference svd (P=0) obs, both after one exact step
m1 = mval27(CE.expand_to_ctmrg3d(oct))
env = CE.CTMRG3D(Ot; trunc_env = notrunc(), trunc_bpeps = notrunc(), Vv = ℂ^2, Vbp = ℂ^2, projectors = :svd, projector_exponent = 0.0,
                 class_projectors = true, west_updates = 1, env0 = start27)
CE.ctmrgstep(env)
m2 = mval27(env)
println(@sprintf("  (2) 5×5×5 cube: octant step m = %.12f, CTMRG3D six exact updates m = %.12f, difference %.1e (expected ≈ 1e-12); start m = %.12f",
                 m1, m2, abs(m1 - m2), mval27(start27)))
