# The vbPEPS of ClusterExpansions (src/bpeps/) on BetterPEPSKit (Lander Burgelman e.a.), the fast variant of the vbPEPS compare (VBPEPS_IMPL = :betterpepskit). It runs in its own environment (development/fast_vbpeps), because BetterPEPSKit needs MPSKit 0.14 and OptimKit 0.5,
# and reads O, M and the start states from the PEPO file as plain arrays. It is the algorithm of bpeps_optimize / bpeps_observables with the improvements of Lander's example.jl: block-Krylov decompositions, a gap cut of the spectrum (truncgap), ImplicitGradient with GMRES, a start environment grown from a product state and a preconditioner for the LBFGS.
module FastBpeps

using LinearAlgebra
using Random
using TensorKit
using BetterPEPSKit
using KrylovKit
using OptimKit
using Zygote
using TimerOutputs

const PEPSKit = BetterPEPSKit   # the PEPSKit-qualified names of ClusterExpansions work unchanged
const to = TimerOutput()

# ----------------------------------------------------------------------------------------------------------------------
# Tensors as plain data (pack_tensor of development/initial_pepos/pepos.jl): (; cod, dom, data) with cod/dom = [(dimension, isdual) per leg] and the dense array
# (legs: codomain first, then domain). Only for spaces without symmetry (ComplexSpace), as the Ising PEPOs.
# ----------------------------------------------------------------------------------------------------------------------
_space(v) = v[2] ? ComplexSpace(v[1])' : ComplexSpace(v[1])
_prodspace(vs) = isempty(vs) ? one(ComplexSpace) : ⊗(map(_space, vs)...)
unpack_tensor(p) = TensorMap(p.data, _prodspace(p.cod) ← _prodspace(p.dom))

# ----------------------------------------------------------------------------------------------------------------------
# Optimization state x = (peps, env2, env3), retraction, transport and symmetrization: as in section 1 of bpeps_helpers.jl
# ----------------------------------------------------------------------------------------------------------------------
function bpeps_retract((peps, env2, env3), η, α)
    (peps´, env2´), ξ = PEPSKit.peps_retract((peps, env2), η, α)
    env3´ = deepcopy(env3)
    return (peps´, env2´, env3´), ξ
end

function bpeps_transport!(ξ, (peps, env2, env3), η, α, (peps´, env2´, env3´))
    return PEPSKit.peps_transport!(ξ, (peps, env2), η, α, (peps´, env2´))
end

function bpeps_symmetrize_retract_and_finalize!(symm, retract = bpeps_retract, (finalize!) = OptimKit._finalize!)
    isnothing(symm) && return retract, finalize!
    function symmetrize_then_finalize!((peps, env2, env3), E, grad, numiter)
        grad_symm = symmetrize!(grad, symm)
        return finalize!((peps, env2, env3), E, grad_symm, numiter)
    end
    function retract_then_symmetrize((peps, env2, env3), η, α)
        (peps´, env2´, env3´), ξ = retract((peps, env2, env3), η, α)
        return (symmetrize!(peps´, symm), env2´, env3´), symmetrize!(ξ, symm)
    end
    return retract_then_symmetrize, symmetrize_then_finalize!
end

# ----------------------------------------------------------------------------------------------------------------------
# Start environment (Lander's tools.jl): grown from a product state by steps of the CTMRG algorithm itself (dense or block-Krylov), with the cut moved
# to a gap of the spectrum (window: how far from χenv the cut may move). The block-Krylov projectors need such a start.
# ----------------------------------------------------------------------------------------------------------------------
# Without the C4v symmetry (SimultaneousCTMRG) we start from a random environment, as bpeps_initial_environment of src/bpeps.
bpeps_initial_environment(::SimultaneousCTMRG, network, χ::Int; window::Int = 4) = CTMRGEnv(network, ComplexSpace(χ))
function bpeps_initial_environment(alg, network, χ::Int; window::Int = 4)
    env₀, = PEPSKit.SparseProjectors.product_env(network, χ; alg, maxgrowth = 40)
    env, = PEPSKit.SparseProjectors.gap_grown_env(network, env₀, χ; alg, window)
    return env
end

# ----------------------------------------------------------------------------------------------------------------------
# Timers inside a function that Zygote differentiates (as section 3 of bpeps_helpers.jl): start and stop a timer of `to`, hidden from Zygote
# ----------------------------------------------------------------------------------------------------------------------
# (with the public manual sections of TimerOutputs, begin_timed_section!/end_timed_section!: this environment has TimerOutputs 1.x, whose internals
# differ from the v0.5 internals that bpeps_helpers.jl uses)
_bpeps_tic(label::String) = PEPSKit.ignore_derivatives(() -> to.enabled ? TimerOutputs.begin_timed_section!(to, label) : nothing)
function _bpeps_toc(tok)
    tok === nothing || PEPSKit.ignore_derivatives(() -> (TimerOutputs.end_timed_section!(to, tok); nothing))
    return nothing
end

# ----------------------------------------------------------------------------------------------------------------------
# The cost function x = (peps, env2, env3) -> (cost, gradient), as section 4 of bpeps_helpers.jl:
#   differentiate_environment = false: the environments are converged outside of Zygote and kept fixed in the gradient
#   differentiate_environment = true:  the gradient goes through the CTMRG (hook_pullback with ImplicitGradient)
# boundary_alg2 and boundary_alg3 are separate copies of the CTMRG algorithm (the block-Krylov state of each network).
# ----------------------------------------------------------------------------------------------------------------------
function generate_bpeps_cost_function(T::InfinitePEPO; symmetrization = nothing, boundary_alg2, boundary_alg3, gradient_alg, differentiate_environment::Bool = false,
                                      start_environments = (n2, n3, env2, env3) -> (env2, env3))
    function cost_from_values(n3, env3, n2, env2)
        tok = _bpeps_tic("bPEPS: network_value and cost")
        λ3 = network_value(n3, env3)
        λ2 = network_value(n2, env2)
        cost = -log(abs(λ3 / λ2))
        _bpeps_toc(tok)
        return cost
    end

    function bpeps_costfun_fixed_env((peps, env2, env3))
        return @timeit to "bPEPS: cost function (value + gradient)" begin
            n2 = InfiniteSquareNetwork(peps)
            n3 = InfiniteSquareNetwork(peps, T)
            env2_0, env3_0 = start_environments(n2, n3, env2, env3)
            env2′, = @timeit to "bPEPS: n2 leading_boundary (CTMRG of <psi|psi>)" leading_boundary(env2_0, n2, boundary_alg2)
            env3′, = @timeit to "bPEPS: n3 leading_boundary (CTMRG of <psi|O|psi>)" leading_boundary(env3_0, n3, boundary_alg3)
            PEPSKit.update!(env2, env2′)
            PEPSKit.update!(env3, env3′)
            E, back = @timeit to "bPEPS: forward pass" Zygote.pullback(
                ψ -> cost_from_values(InfiniteSquareNetwork(ψ, T), env3, InfiniteSquareNetwork(ψ), env2), peps,
            )
            gs = @timeit to "bPEPS: backward pass (gradient of the network values)" back(one(E))
            g = only(gs)
            @timeit to "bPEPS: symmetrize gradient" symmetrize!(g, symmetrization)
            (E, g)
        end
    end

    function forward(ψ, env2, env3)
        n2 = InfiniteSquareNetwork(ψ)
        tok = _bpeps_tic("bPEPS: n2 leading_boundary (CTMRG of <psi|psi>)")
        env2′, = PEPSKit.hook_pullback(leading_boundary, env2, n2, boundary_alg2; alg_rrule = gradient_alg)
        _bpeps_toc(tok)
        n3 = InfiniteSquareNetwork(ψ, T)
        tok = _bpeps_tic("bPEPS: n3 leading_boundary (CTMRG of <psi|O|psi>)")
        env3′, = PEPSKit.hook_pullback(leading_boundary, env3, n3, boundary_alg3; alg_rrule = gradient_alg)
        _bpeps_toc(tok)
        PEPSKit.ignore_derivatives() do
            PEPSKit.update!(env2, env2′)
            PEPSKit.update!(env3, env3′)
        end
        return cost_from_values(n3, env3′, n2, env2′)
    end

    function bpeps_costfun_differentiated_env((peps, env2, env3))
        return @timeit to "bPEPS: cost function (value + gradient)" begin
            E, back = @timeit to "bPEPS: forward pass" Zygote.pullback(ψ -> forward(ψ, env2, env3), peps)
            gs = @timeit to "bPEPS: backward pass (gradient through CTMRG)" back(one(E))
            g = only(gs)
            @timeit to "bPEPS: symmetrize gradient" symmetrize!(g, symmetrization)
            (E, g)
        end
    end

    return differentiate_environment ? bpeps_costfun_differentiated_env : bpeps_costfun_fixed_env
end

# ----------------------------------------------------------------------------------------------------------------------
# bpeps_optimize / bpeps_observables: as in bpeps_main.jl, with O the 2D PEPO tensor (bpeps_pepo_tensor of ClusterExpansions) and the start state psi0 (an InfinitePEPS) given, because its power method is a function of ClusterExpansions.
# Keywords as bpeps_optimize, and: boundary_c4v (C4vCTMRG, or SimultaneousCTMRG, which always has dense decompositions), symmetric (RotateReflect() or none), sparse (block-Krylov or dense decompositions),
# truncation_window and truncation_rtol (the gap cut of truncgap), gradient_tol, gradient_maxiter and gradient_krylovdim (the GMRES solver of ImplicitGradient),
# precondition, regularization and regularization_min (LocalPreconditioner), stall_iterations, stall_calls and stall_tol (stop when f no longer decreases; stall_tol = 0: never),
# boundary_tol and boundary_tol_fresh (the CTMRG of the optimization, and of the guard and the result)
# ----------------------------------------------------------------------------------------------------------------------
struct BpepsTimeLimit <: Exception end
struct BpepsGuardStop <: Exception end

# the CTMRG with the gap cut and (sparse = true) block-Krylov decompositions; with block-Krylov the last Ritz value of every sector is not trusted
# for the cut (margin = 1). Without the C4v symmetry the projectors contain 1/√S of the singular values S, so there we keep the χenv largest ones above SIMULTANEOUS_RTOL times the largest
const SIMULTANEOUS_RTOL = 1.0e-8
function bpeps_boundary_alg(χenv::Int; boundary_c4v::Bool = true, sparse::Bool = true, truncation_window::Int = 4, truncation_rtol = 1.0e-3,
                            boundary_tol = 1.0e-8, boundary_maxiter = 400, boundary_verbosity = 0)
    boundary_c4v || return SimultaneousCTMRG(; tol = boundary_tol, maxiter = boundary_maxiter, verbosity = boundary_verbosity, trunc = truncrank(χenv) & trunctol(; rtol = SIMULTANEOUS_RTOL))
    trunc = truncgap(χenv; window = truncation_window, margin = sparse ? 1 : 0, rtol = truncation_rtol)
    decomposition = sparse ? (; decomposition_alg = (; alg = :BlockKrylov)) : (;)
    return C4vCTMRG(; tol = boundary_tol, maxiter = boundary_maxiter, verbosity = boundary_verbosity, trunc, decomposition...)
end

function bpeps_optimize(
        O, psi0, χpeps::Int, χenv::Int;
        boundary_c4v::Bool = true, symmetric::Bool = true, sparse::Bool = true, truncation_window::Int = 4, truncation_rtol = 1.0e-3,
        boundary_tol = 1.0e-6, boundary_tol_fresh = 1.0e-8, boundary_maxiter = 400, boundary_verbosity = 0,
        gradient_tol = 1.0e-6, gradient_maxiter = 20, gradient_krylovdim = 30,
        optimizer_memory = 64, optimizer_tol = 1.0e-6, optimizer_maxiter = 75, optimizer_verbosity = 0,
        precondition::Bool = true, regularization = 100.0, regularization_min = 1.0e-4, stall_iterations::Int = 5, stall_calls::Int = 30, stall_tol = 1.0e-8,
        state0 = nothing, differentiate_environment::Bool = false, max_seconds = Inf,
        guard_every::Int = 0, guard_early_every::Int = 10, guard_early_until::Int = 0, guard_tol = 1.0e-5, guard_jump = 100.0, guard_reset::Bool = true,
        more_rounds::Bool = true, stall_gradient = 5.0e-4, jump_factor = 10.0, jump_min = 1.0e-4,
    )
    t_start = time()
    T = InfinitePEPO(O)
    symmetrization = symmetric ? RotateReflect() : nothing

    ctmrg(tol) = bpeps_boundary_alg(χenv; boundary_c4v, sparse, truncation_window, truncation_rtol, boundary_tol = tol, boundary_maxiter, boundary_verbosity)
    boundary_alg, fresh_alg = ctmrg(boundary_tol), ctmrg(boundary_tol_fresh)
    gradient_alg = ImplicitGradient(; tol = gradient_tol, solver_alg = (; alg = :GMRES, krylovdim = gradient_krylovdim, maxiter = gradient_maxiter))
    optimizer_alg = LBFGS(optimizer_memory; gradtol = optimizer_tol, maxiter = optimizer_maxiter, verbosity = optimizer_verbosity)

    if state0 === nothing
        psi_start = @timeit to "bPEPS: symmetrize and normalize initial state" PEPSKit.peps_normalize(symmetrize!(deepcopy(psi0), symmetrization))
        env2_0, env3_0 = @timeit to "bPEPS: initial CTMRG environments" begin
            (bpeps_initial_environment(boundary_alg, InfiniteSquareNetwork(psi_start), χenv; window = truncation_window),
             bpeps_initial_environment(boundary_alg, InfiniteSquareNetwork(psi_start, T), χenv; window = truncation_window))
        end
    else
        psi_start, env2_0, env3_0 = state0
    end

    # A round that ends too early (a failed guard check, or f no longer decreases while the gradient is still above stall_gradient) is followed by the
    # next one, from the last good state: first with a larger δ in the preconditioner, then careful: every call grows its environments from zero
    # instead of starting from those of the previous call.
    rounds = [(; δ = regularization_min, careful = false)]
    guard_every > 0 && more_rounds && push!(rounds, (; δ = 100regularization_min, careful = false), (; δ = 100regularization_min, careful = true))
    current = Ref(1)
    careful() = rounds[current[]].careful
    initial_environment(n) = bpeps_initial_environment(boundary_alg, n, χenv; window = truncation_window)
    start_environments(n2, n3, env2, env3) = careful() ? (initial_environment(n2), initial_environment(n3)) : (env2, env3)
    # one copy of the algorithm per network (block-Krylov state)
    costfun = generate_bpeps_cost_function(T; symmetrization, boundary_alg2 = deepcopy(boundary_alg), boundary_alg3 = deepcopy(boundary_alg),
                                           gradient_alg, differentiate_environment, start_environments)
    retract, finalize! = bpeps_symmetrize_retract_and_finalize!(symmetrization, bpeps_retract)

    # Preconditioner: instead of the gradient g the LBFGS uses g̃ with (N + δ) g̃ = g, N = the environment of one tensor of <psi|psi> (the overlap of two
    # changes of the tensor) and δ = regularization * |g|^2 / iteration, but at least regularization_min. The steps then account for how much a change of the tensor
    # changes the state. Without the minimum, directions that the environment does not see (N ≈ 0) become very large, and the norm of psi can go to another solution.
    preconditioner = precondition ? PEPSKit.LocalPreconditioner(; regularization, krylovdim = 30, tol = 1.0e-10) : nothing
    tol_state = Ref((; iter = 0, gradnorm = 1.0))
    function precondition_gradient(x, g)
        precondition || return deepcopy(g)
        return @timeit to "bPEPS: preconditioner" begin
            # the gradient norm for which δ has at least its minimum
            (; iter, gradnorm) = tol_state[]
            gradnorm = max(gradnorm, sqrt(rounds[current[]].δ * max(iter, 1) / regularization))
            g̃ = PEPSKit.peps_precondition((x[1], x[2]), g, (; iter, gradnorm), preconditioner)
            symmetrize!(PEPSKit.peps_project_tangent(g̃, x[1]), symmetrization)
        end
    end

    # Extra stop: the lowest f went down by less than stall_tol in the last stall_iterations iterations, or in the last stall_calls calls of the cost function
    # (line searches without progress). Near βc the gradient can stay above optimizer_tol, because f makes small jumps when the gap cut changes the boundary dimension.
    f_lowest = Tuple{Int, Float64}[]    # (calls, lowest f) after every iteration
    stalled = Ref(false)
    function shouldstop(x, f, g, numfg, numiter, t)
        push!(f_lowest, (numfg, isempty(f_lowest) ? f : min(f, f_lowest[end][2])))
        old = max(length(f_lowest) - stall_iterations, something(findlast(p -> p[1] <= numfg - stall_calls, f_lowest), 0))
        return numiter >= optimizer_maxiter || (old >= 1 && f_lowest[old][2] - f_lowest[end][2] < stall_tol)
    end

    # A step α along η can lower f by about α * |<g, η>|. If f goes down much more, the CTMRG has jumped to another solution: we then give the line search a
    # higher f with an upward slope, so that it takes a smaller step.
    last_point = Ref{Any}(nothing)      # (f, g) of the last iteration
    slope = Ref(0.0)                    # α * <g, η> of the present step
    function retract_with_slope(x, η, α)
        last_point[] === nothing || (slope[] = α * PEPSKit.real_inner(x, last_point[][2], η))
        return retract(x, η, α)
    end
    function without_jump((f, g))
        last_point[] === nothing && return f, g
        f0, g0 = last_point[]
        f0 - f > jump_factor * abs(slope[]) + jump_min || return f, g
        jumps[] += 1
        optimizer_verbosity >= 2 && @info "bPEPS: f jumps from $f0 to $f, we take a smaller step"
        return 2f0 - f, -1.0 * g0
    end

    ncalls = Ref(0)
    iters_done = Ref(0)
    jumps = Ref(0)
    last_state = Ref{Any}(nothing)
    history = Tuple{Float64, Float64}[]     # the time (s) and f after every iteration

    # Guard (guard_every > 0): every guard_every iterations (every guard_early_every up to iteration guard_early_until), or when the gradient norm
    # jumps above guard_jump times its lowest value so far,
    # we compute the cost of the current psi with fresh environments. If it differs more than guard_tol from the cost of the optimization,
    # the environments carried along no longer fit psi: we stop and keep the last state that passed. Otherwise this state is the new last good
    # state and (guard_reset) the optimization continues with the fresh environments.
    last_good = Ref{Any}(nothing)
    guard_checks = Ref(0)
    guard_stopped = Ref(false)
    guard_good_iter = Ref(0)            # iteration of the last good state (0 = the start state)
    ng_min = Ref(Inf)
    function fresh_environments(psi)
        n2, n3 = InfiniteSquareNetwork(psi), InfiniteSquareNetwork(psi, T)
        env2, = leading_boundary(initial_environment(n2), n2, deepcopy(fresh_alg))
        env3, = leading_boundary(initial_environment(n3), n3, deepcopy(fresh_alg))
        return -log(abs(network_value(n3, env3) / network_value(n2, env2))), env2, env3
    end
    function counted_costfun(x)
        # Check if time is finished after a single cost evaluation/call inside a LBFGS step
        iters_done[] > 0 && time() - t_start > max_seconds && throw(BpepsTimeLimit())
        ncalls[] += 1
        t_call = time()
        res = without_jump(costfun(x))
        optimizer_verbosity >= 2 && @info "bPEPS: cost-function call $(ncalls[]) took $(round(time() - t_call; digits = 1)) s"
        return res
    end
    function finalize_limited!(x, f, g, numiter)
        x, f, g = finalize!(x, f, g, numiter)
        last_state[] = (x, f)
        push!(history, (time() - t_start, f))
        iters_done[] = numiter
        # x = (peps, env2, env3), needed to give because g⋅g depends on location x of curved parameter space
        ng = sqrt(PEPSKit.real_inner(x, g, g))
        tol_state[] = (; iter = numiter, gradnorm = ng)
        if guard_every > 0 && !careful()
            # Smallest norm seen so far
            ng_min[] = min(ng_min[], ng)
            
            # If guard_every number of iterations or if gradient norm jumps above guard_jump
            if numiter % guard_every == 0 || (numiter <= guard_early_until && numiter % guard_early_every == 0) ||
               (guard_jump > 0 && ng > guard_jump * ng_min[])
                f_fresh, env2f, env3f = @timeit to "bPEPS: guard (fresh cost)" fresh_environments(x[1])
                guard_checks[] += 1
                optimizer_verbosity >= 2 && @info "bPEPS guard at iteration $numiter: f $f, f_fresh $f_fresh, gradient $ng"
                # If fresh and carried cost differ too much, then stop run
                if !(abs(f_fresh - f) <= guard_tol)
                    throw(BpepsGuardStop())
                end
                
                # If guard reset is True: replace carried environments by fresh environments
                if guard_reset
                    f_fresh - f > stall_tol && empty!(f_lowest)
                    # Recalculate the cost and gradient (before this x had still old env's )
                    last_point[] = nothing
                    x, f, g = finalize!((x[1], env2f, env3f), counted_costfun((x[1], env2f, env3f))..., numiter)
                    ng = sqrt(PEPSKit.real_inner(x, g, g))
                end
                last_good[] = (x, f, ng)
                guard_good_iter[] = numiter
            end
        end
        last_point[] = (f, g)
        # Check if time is finished after a full LBFGS step
        numiter > 0 && time() - t_start > max_seconds && throw(BpepsTimeLimit())
        return x, f, g
    end

    local psi, env2, env3, cost, normgradhistory
    timed_out = false
    x_start = (psi_start, env2_0, env3_0)
    try
        # the start state is the first last good state (its environments are fresh)
        if guard_every > 0
            f0, g0 = counted_costfun(x_start)
            last_good[] = (deepcopy(x_start), f0, sqrt(PEPSKit.real_inner(x_start, g0, g0)))
        end
        for r in eachindex(rounds)
            current[], stalled[] = r, false
            try
                (psi, env2, env3), cost, _, _, normgradhistory = @timeit to "bPEPS: LBFGS optimization" optimize(
                    counted_costfun, x_start, optimizer_alg;
                    inner = PEPSKit.real_inner, retract = retract_with_slope, (transport!) = bpeps_transport!, (finalize!) = finalize_limited!,
                    precondition = precondition_gradient, shouldstop,
                )
                # the last state must pass the guard too, and we keep its new environments
                if guard_every > 0
                    f_fresh, env2f, env3f = @timeit to "bPEPS: guard (fresh cost)" fresh_environments(psi)
                    guard_checks[] += 1
                    abs(f_fresh - cost) <= guard_tol || throw(BpepsGuardStop())
                    env2, env3, cost = env2f, env3f, f_fresh
                    last_good[] = ((psi, env2, env3), cost, last(normgradhistory))
                end
                # stopped by shouldstop, or by OptimKit because a line search made no progress
                ng = last(normgradhistory)
                stalled[] = ng > optimizer_tol && iters_done[] < optimizer_maxiter
                (stalled[] && ng > stall_gradient && r < length(rounds)) || break
                x_start = (psi, env2, env3)
            catch err
                (err isa BpepsGuardStop && r < length(rounds)) || rethrow()
                x_start = first(last_good[])
            end
            optimizer_verbosity >= 2 && @info "bPEPS: round $r ended too early, we continue with $(rounds[r + 1])"
            x_start = deepcopy(x_start)
            empty!(f_lowest)
            ng_min[] = Inf
            tol_state[] = (; iter = 0, gradnorm = 1.0)
            last_point[] = nothing
        end
    catch err
        (err isa BpepsTimeLimit || err isa BpepsGuardStop) || rethrow()
        normgradhistory = nothing
        if err isa BpepsGuardStop && last_good[] !== nothing
            guard_stopped[] = true
            (psi, env2, env3), cost, ng_good = last_good[]
            normgradhistory = [ng_good]
        else
            (psi, env2, env3), cost = last_state[]
            timed_out = err isa BpepsTimeLimit
        end
    end
    numfg = ncalls[]
    normgrad = normgradhistory === nothing ? NaN : last(normgradhistory)
    return (; psi, env2, env3, cost, numfg, normgrad, timed_out, stalled = stalled[], guard_checks = guard_checks[], guard_stopped = guard_stopped[],
             guard_good_iter = guard_good_iter[], round = current[], jumps = jumps[], history, checked = guard_every > 0 && !timed_out && !guard_stopped[])
end

# ⟨M⟩ = ⟨ψ|M|ψ⟩ / ⟨ψ|O|ψ⟩ on the converged state (M = the 2D tensor of the observable, bpeps_pepo_tensor(PEPO, obs) of ClusterExpansions)
function bpeps_observables(O, Ms, result)
    n3 = InfiniteSquareNetwork(result.psi, InfinitePEPO(O))
    den = @timeit to "bPEPS: observable denominator (O)" PEPSKit._contract_site((1, 1), n3, result.env3)
    return [(@timeit to "bPEPS: observable numerator (M)" PEPSKit.contract_local_tensor((1, 1, 1), M, n3, result.env3)) / den for M in Ms]
end

# The cost -log|λ3/λ2| of psi with new environments: grown from the start environment and converged with the CTMRG of the optimization, instead of
# starting from the environments that the optimization carried along. If the two differ, the optimization sat on another fixed point of the CTMRG.
function bpeps_fresh_cost(O, psi, χenv::Int; boundary_c4v::Bool = true, sparse::Bool = true, truncation_window::Int = 4, truncation_rtol = 1.0e-3,
                          boundary_tol_fresh = 1.0e-8, boundary_maxiter = 400, kwargs...)
    alg = bpeps_boundary_alg(χenv; boundary_c4v, sparse, truncation_window, truncation_rtol, boundary_tol = boundary_tol_fresh, boundary_maxiter)
    n2 = InfiniteSquareNetwork(psi)
    n3 = InfiniteSquareNetwork(psi, InfinitePEPO(O))
    @timeit to "bPEPS: fresh cost (check)" begin
        env2, = leading_boundary(bpeps_initial_environment(alg, n2, χenv; window = truncation_window), n2, deepcopy(alg))
        env3, = leading_boundary(bpeps_initial_environment(alg, n3, χenv; window = truncation_window), n3, deepcopy(alg))
        -log(abs(network_value(n3, env3) / network_value(n2, env2)))
    end
end

# The leading eigenvalues λ_k / λ_1 of the transfer matrix of the boundary (the edge tensors) of ⟨ψ|ψ⟩ (env2) and of ⟨ψ|O|ψ⟩ (env3).
# The correlation length is ξ = -1 / ln|λ_2| and the gap δ = ln|λ_2 / λ_3| (the transfer-matrix extrapolation uses both).
function bpeps_transfer_spectra(result; num_vals::Int = 6)
    spectrum(env) = ComplexF64.(first(correlation_length(result.psi, env; num_vals)[3]))
    return (; λ2 = spectrum(result.env2), λ3 = spectrum(result.env3))
end

# ----------------------------------------------------------------------------------------------------------------------
# The interface for the scripts (the tensors come packed from the PEPO file)
# ----------------------------------------------------------------------------------------------------------------------
const STATES = Dict{String, Any}()     # (psi, env2, env3) of the last observation of every case, for the warm start

# One observation: optimize (warm start from STATES[warm_from] if warm, otherwise from psi0p, the packed start tensor) and measure M; the state is kept
# in STATES[key]. Mp is one packed tensor or a vector of them; m is then one value or the vector of values. fresh_check = true also gives f_fresh,
# the cost of the final psi with new environments (bpeps_fresh_cost; NaN otherwise). spectra = true also gives the spectra of bpeps_transfer_spectra and psi as a plain array.
# Returns (; cost, numfg, timed_out, normgrad, m, f_fresh, ...).
function run_observation(key::String, Op, Mp, psi0p, χpeps::Int, χenv::Int; warm::Bool, seed::Int, warm_from::String = key, fresh_check::Bool = false,
                         spectra::Bool = false, kwargs...)
    Random.seed!(seed)
    O = unpack_tensor(Op)
    Ms = Mp isa AbstractVector ? map(unpack_tensor, Mp) : [unpack_tensor(Mp)]
    psi0 = psi0p === nothing ? nothing : InfinitePEPS(unpack_tensor(psi0p))
    state0 = warm ? deepcopy(STATES[warm_from]) : nothing
    result = @timeit to "expectation_value (vbPEPS and observable)" begin
        r = bpeps_optimize(O, psi0, χpeps, χenv; state0, kwargs...)
        (; r, ms = ComplexF64.(bpeps_observables(O, Ms, r)))
    end
    STATES[key] = (result.r.psi, result.r.env2, result.r.env3)
    # after the last guard check the cost already belongs to new environments
    f_fresh = !fresh_check ? NaN : result.r.checked ? result.r.cost : bpeps_fresh_cost(O, result.r.psi, χenv; kwargs...)
    sp = spectra ? (; bpeps_transfer_spectra(result.r)..., psi = convert(Array, result.r.psi[1, 1])) : (;)
    return (; cost = result.r.cost, numfg = result.r.numfg, timed_out = result.r.timed_out, stalled = result.r.stalled, normgrad = result.r.normgrad,
            m = Mp isa AbstractVector ? result.ms : only(result.ms), f_fresh, guard_checks = result.r.guard_checks, guard_stopped = result.r.guard_stopped,
            guard_good_iter = result.r.guard_good_iter, round = result.r.round, jumps = result.r.jumps, history = result.r.history, sp...)
end

# The state of the kept start becomes the warm start of the next observation
copy_state!(key::String, from::String) = (STATES[key] = STATES[from]; nothing)

# The timer as a plain Dict (TimerOutputs.todict); and a reset (at the start of every case)
timer_dict() = TimerOutputs.todict(to)
reset_timer() = (reset_timer!(to); empty!(STATES); nothing)
set_blas_threads(n::Int) = (BLAS.set_num_threads(n); BLAS.get_num_threads())
peak_memory_gib() = Sys.maxrss() / 2^30

end # module FastBpeps
