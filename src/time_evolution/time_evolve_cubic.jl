function get_PEPO_cubic(T, pspace, PEPO, spaces)
    highest = [maximum([i[dir] for i = keys(PEPO)]) for dir = 1:6]
    highest_loop = [minimum([i[dir] for i = keys(PEPO)]) for dir = 1:6]
    conjugated = Bool[0, 0, 0, 1, 1, 1]
    O = zeros(T, SumSpace(pspace) ⊗ SumSpace(pspace)', ⊗([conj ? (get_sum_space(h, hloop, spaces))' : get_sum_space(h, hloop, spaces) for (conj,h,hloop) = zip(conjugated,highest,highest_loop)]...))
    for (key, tens) = PEPO
        key = [i < 0 ? h - i + 1 : i + 1 for (i,h) = zip(key,highest)]
        O[1,1,key...] = tens
    end
    return O
end

function construct_levels(key)
    return [(0, key[1], key[2], 0, key[3], key[4]),
    (key[1], 0, key[2], key[3], 0, key[4]),
    (key[1], key[2], 0, key[3], key[4], 0)
    ]
end

function construct_tensors(tens, TS; T = scalartype(tens))
    VS = domain(tens)
    VS1 = [TS, VS[1], VS[2], TS', VS[3], VS[4]]
    VS2 = [VS[1], TS, VS[2], VS[3], TS', VS[4]]
    VS3 = [VS[1], VS[2], TS, VS[3], VS[4], TS']

    F1 = isomorphism(VS, TS ⊗ VS[1] ⊗ VS[2] ⊗ TS' ⊗ VS[3] ⊗ VS[4])
    F2 = isomorphism(VS, VS[1] ⊗ TS ⊗ VS[2] ⊗ VS[3] ⊗ TS' ⊗ VS[4])
    F3 = isomorphism(VS, VS[1] ⊗ VS[2] ⊗ TS ⊗ VS[3] ⊗ VS[4] ⊗ TS')

    tens1 = tens * F1
    tens2 = tens * F2
    tens3 = tens * F3
    
    return [tens1, tens2, tens3]
end

function construct_cubic_CE(O_2D)
    keys_3D = []
    tensors_3D = []

    TS = domain(O_2D[(0,0,0,0)])[1]
    for (key,tens) in O_2D
        push!(keys_3D, construct_levels(key)...)
        push!(tensors_3D, construct_tensors(tens, TS)...)
    end
    return Dict(zip(keys_3D, tensors_3D))
end

# The same for three 2D cluster expansions, one per plane: (NORTH, EAST), (UP, EAST) and (UP, NORTH). A line along one axis is in two planes, and its tensors must be the same in both.
function construct_cubic_CE(O_2Ds::Tuple; tol = 1e-10)
    PEPO = Dict()
    for (plane, O_2D) in enumerate(O_2Ds)
        TS = domain(O_2D[(0,0,0,0)])[1]
        for (key, tens) in O_2D
            key3, tens3 = construct_levels(key)[plane], construct_tensors(tens, TS)[plane]
            haskey(PEPO, key3) && norm(PEPO[key3] - tens3) > tol * norm(tens3) &&
                error("construct_cubic_CE: the tensors of level $key3 differ between two planes (the bond terms of an anisotropic model must give positive bond matrices)")
            PEPO[key3] = tens3
        end
    end
    return PEPO
end

# SUPER IMPORTANT: this runs the 2D cluster expansion, embeds it into 3D, assmebles one tensor and converts it to plain ComplexF64
# For an anisotropic model ce_alg.twosite_op is the tuple of the bond terms along (UP, NORTH, EAST), and every plane has its own 2D cluster expansion.
function evolution_operator_cubic(ce_alg::ClusterExpansion, β::Number; T_conv = ComplexF64)
    pspace = domain(ce_alg.onesite_op)[1]
    if β == 0.0
        vspace = ce_alg.spaces(0)
        t = id(T_conv, pspace ⊗ vspace ⊗ vspace ⊗ vspace)
        return permute(t, ((1,5),(6,7,8,2,3,4)))
    end
    PEPO_2D(twosite_op) = @timeit to "CE: clusterexpansion (2D PEPO)" clusterexpansion(ce_alg.T, ce_alg.p, β, twosite_op, ce_alg.onesite_op; nn_term = ce_alg.nn_term, spaces = ce_alg.spaces, verbosity = ce_alg.verbosity, symmetry = (ce_alg.symmetry == "Oh") ? "C4v" : nothing , solving_loops = ce_alg.solving_loops, svd = ce_alg.svd)[1]
    PEPO_3D = @timeit to "CE: construct_cubic_CE (embed in 3 planes)" if ce_alg.twosite_op isa Tuple
        (; symmetry, p) = ce_alg
        (isnothing(symmetry) && p <= 3) || error("an anisotropic model needs symmetry = nothing and p <= 3")
        U, N, E = ce_alg.twosite_op
        construct_cubic_CE((PEPO_2D((N, E)), PEPO_2D((U, E)), PEPO_2D((U, N))))
    else
        construct_cubic_CE(PEPO_2D(ce_alg.twosite_op))
    end
    
    # This function creates the real 3D Block tensor O from the DICT PEPO
    O_clust_full = @timeit to "CE: get_PEPO_cubic (SumSpace tensor)" get_PEPO_cubic(ce_alg.T, pspace, PEPO_3D, ce_alg.spaces)

    O_clust_full_tm = @timeit to "CE: convert SumSpace tensor to TensorMap" convert(TensorMap, O_clust_full)
    O = zeros(T_conv, codomain(O_clust_full_tm), domain(O_clust_full_tm))
    @timeit to "CE: convert scalartype (block copy)" begin
        for (f_full, f_conv) in zip(blocks(O_clust_full_tm), blocks(O))
            f_conv[2] .= f_full[2]
        end
    end
    return O # Don't normalize, otherwise Atsushi will be mad.
end

function time_evolve_cubic(
    ce_alg::Union{ClusterExpansion,TrotterDecomposition},
    time_alg::StaticTimeEvolution,
    trunc_alg::EnvTruncation,
    observable;
    finalize! = nothing,
    A0 = nothing,
    skip_first::Bool = false,
    saving::Bool = true,
    saving_frequency::Int = 1,
    normalizing::Bool = true,
    trunc_alg_start = nothing
)
    if isnothing(trunc_alg_start)
        As = AbstractTensorMap[evolution_operator_cubic(ce_alg, β) for β = time_alg.βs_helper]
    else
        As = AbstractTensorMap[approximate_state(evolution_operator_cubic(ce_alg, β), trunc_alg_start; rot_invariance = trunc_alg.rot_invariance)[1] for β = time_alg.βs_helper]
    end
    times = copy(time_alg.βs_helper)
    if isnothing(A0)
        A = evolution_operator_cubic(ce_alg, time_alg.β₀)
    else
        A = A0
    end
    if skip_first
        obs = nothing
        expvals = []
    else
        obs = observable(A, 0)
        expvals = [obs]
    end
    push!(As, copy(A))
    push!(times, time_alg.β₀)
    errors = []
    for (i,ind) in enumerate(time_alg.update_list)
        if ind <= length(As)
            A, ϵ = approximate_state((A, As[ind]), trunc_alg; rot_invariance = trunc_alg.rot_invariance)
        elseif ind == i
            A, ϵ = approximate_state((A, A), trunc_alg; rot_invariance = trunc_alg.rot_invariance)
        else
            error("Cannot perform time evolution without saving intermediaire steps for this time algorithm")
        end
        if normalizing
            A /= norm(A)
        end
        obs = observable(A, i)
        push!(errors, ϵ)
        push!(times, times[end] + times[ind])
        if saving
            push!(expvals, obs)
            if mod(i, saving_frequency) == 0
                push!(As, copy(A))
            end
        end
        if time_alg.verbosity > 1
            @info "Time evolution step $(i) with β = $(times[end]), obs = $(obs)"
            @info "Bond dimension is now $(dim(domain(A)[1]))"
            if time_alg.verbosity > 2
                @info "Current norm is $(norm(A))"
            end
        end
        if !isnothing(finalize!)
            finalize!(As, expvals, i)
        end
    end
    if saving
        return times[length(time_alg.βs_helper)+1:end], expvals, As[length(time_alg.βs_helper)+1:end], errors
    else
        return times[end], obs, A, errors
    end
end