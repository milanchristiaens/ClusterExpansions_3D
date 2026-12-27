# Which way of building the PEPO of ρ(β) is best for a model, a bond dimension D_CE and a time step Δβ? We build it with every method of PEPO_METHODS (models.jl),
# contract it with BP and compare the order parameter and the second observable with those of a reference: the PEPO evolved at the large bond dimension D_REF with the smallest Δβ.
# The method "evolved" is the evolution at D_evolve before any cut: its error shows what the methods that cut only once can reach.
# All values have the same contraction error, so the differences come from the truncation and the time step. BP favours a cut that is built on its own messages (trace, and there a small weight),
# so at a few β we also contract with the octant at small dims (contraction "octant" in the results file); from those rows we choose the method and the weight.

using TensorKit
using TensorKitTensors
using MPSKit
using PEPSKit
using ClusterExpansions
using LinearAlgebra
using JLD2
using Random
using Printf
using Dates

include(joinpath(@__DIR__, "..", "..", "initial_pepos", "models.jl"))
include(joinpath(@__DIR__, "..", "..", "initial_pepos", "pepos.jl"))
include(joinpath(@__DIR__, "..", "..", "tools", "run_tools.jl"))

# ======================================================================================================================
# Settings (a Hortense job may pass CE_MODELS (names separated by +), CE_ITE_DCES and CE_ITE_BETAS (separated by _), CE_ITE_METHODS (separated by +), CE_ITE_FACTORS, CE_ITE_OCTANT, CE_ITE_CORES)
# ======================================================================================================================
const RUN_MODELS = split(get(ENV, "CE_MODELS", "tfim_g2+tfim_g3.5+tfim_g4.5+tfim_layer+bh_b+heis_af+xxz_d2+xy_h1.5+bh_a"), '+')
const DCES = parse.(Int, split(get(ENV, "CE_ITE_DCES", "3_4_5"), '_'))              # only those below D_evolve of the model
# trace with several weights of the response E (trace alone: TRACE_WEIGHT); the other weights only at the D_CE of WEIGHT_DCES, at a larger D_CE they hardly matter
const METHODS = split(get(ENV, "CE_ITE_METHODS", "local+once+trace_w0.0001+trace_w0.001+trace_w0.01+trace_w0.03+trace+local_bp+octant+steptrace+double"), '+')
const WEIGHT_DCES = [3, 4]
const DBETA_FACTORS = parse.(Float64, split(get(ENV, "CE_ITE_FACTORS", "0.5_1_2"), '_'))   # Δβ = factor × dbeta of the model; the smallest one gives the reference
# the reference, a cut between two groups of singular values (CE_ITE_DREF: another one for all models)
const D_REF = Dict("tfim_g2" => 8, "tfim_g3.5" => 8, "tfim_g4.5" => 8, "tfim_layer" => 8, "bh_b" => 10, "heis_af" => 10, "xxz_d2" => 10, "xy_h1.5" => 8, "bh_a" => 5)
const DREF = parse(Int, get(ENV, "CE_ITE_DREF", "0"))
const BETAS = get(ENV, "CE_ITE_BETAS", "")                                          # empty: the β of the model
# the second contraction: (chienv, chipeps) of the octant (empty: none), only for the dbeta of the model, at the first OCTANT_NEAR β from OCTANT_FROM * βc on and at the β closest to OCTANT_HIGH * βc.
# The layered model has no cube symmetry: the octant without symmetry; for bh_a and xy_h1.5 the traced O is complex. Both are slower and use SMALL_DIMS
const OCTANT_DIMS = parse.(Int, split(get(ENV, "CE_ITE_OCTANT", "6_3"), '_'; keepempty = false))
const SMALL_DIMS = (4, 2)
# the Ising models: with chipeps = 3 the octant keeps two or three directions, depending on D (it does not cut between the third and the fourth value, which are nearly equal), so different D would not have the same contraction error
const ISING_DIMS = (6, 2)
const OCTANT_RAM_GIB = 3                            # the contraction of the observables at OCTANT_DIMS is sliced to this memory (at D = 10 it does not fit otherwise)
const OCTANT_FROM, OCTANT_NEAR, OCTANT_HIGH = 0.98, 4, 1.5
octant_kwargs(m) = (; (is_layered(m) ? (; ctm_alg = CTMRG3DOctantGeneral) : (; ctm_alg = CTMRG3DOctant, face_projector = :lead_weighted))..., init = :bp, miniter = 3, maxiter = 300, tol = 1.0e-6,
                      ram_gib = small_octant(m) ? nothing : OCTANT_RAM_GIB)
small_octant(m) = is_layered(m) || m.kind in (:bose_hubbard, :xy_field)
octant_dims(m) = small_octant(m) ? SMALL_DIMS : m.kind === :ising ? ISING_DIMS : OCTANT_DIMS
const CORES = parse(Int, get(ENV, "CE_ITE_CORES", string(Threads.nthreads())))
const BP_TOL = 1.0e-11
const BP_MAXITER = 50_000
# ======================================================================================================================

# the β of the model, rounded to multiples of the largest Δβ
function check_betas(m, dbetas)
    βs = isempty(BETAS) ? compare_betas(m) : parse.(Float64, split(BETAS, '_'))
    db = maximum(dbetas)
    return sort(unique(round.(round.(βs ./ db) .* db; digits = 6)))
end

# The order parameter and the second observable from the two observables of the model. bh_b and heis_af: the length of the order parameter, and its part perpendicular to the field, which must be 0
order_and_second(m, v) = m.kind === :ising ? (abs(v[1]), v[2]) : m.kind === :bose_hubbard ? (abs(v[2]), v[1]) : m.kind === :xy_field ? (abs(v[2]), abs(v[1])) :
                         (hypot(v[1], v[2]), abs(v[2]))
second_name(m) = m.kind === :ising ? "sx" : m.kind === :bose_hubbard ? "n" : m.kind === :xy_field ? "Sz" : "perpendicular"

# Contraction of a PEPO with BP or the octant: (order parameter, second observable, note). bh_a and xy_h1.5: the long runs need a traced O that is real (real_part_pepo); when it is not, we
# contract the complex PEPO here and the note says "complex O"
function observe(m, PEPO; contraction = "BP")
    try
        obss = model_observables(m)
        o_imag = scalartype(PEPO) <: Real ? 0.0 : traced_imag(PEPO)
        O, warning = o_imag < IMAG_TOL ? (real_part_pepo(PEPO), "") : (PEPO, @sprintf("; complex O (%.1e)", o_imag))
        if contraction == "BP"
            vals, _, ϵs = bp_expectation_value(O, obss; init = model_init(m), init_seed = 1, maxiter = BP_MAXITER, tol = BP_TOL, return_messages = true)
            conv = ϵs[end] < BP_TOL
        else
            kw, dims = octant_kwargs(m), octant_dims(m)
            vals, _, ϵs = MPSKit.expectation_value(O, obss, ℂ^dims[2], ℂ^dims[1]; return_env = true, kw...)
            conv = ϵs[end] < kw.tol
        end
        return (order_and_second(m, real.(vals))..., (conv ? "ok" : "$contraction not converged") * warning)
    catch err
        return (NaN, NaN, "ERROR: " * replace(first(sprint(showerror, err), 80), ',' => ';', '\n' => ' '))
    end
end

# one row of the results file of the model
function record(row)
    path = joinpath(mkpath(model_data_dir("checks/check_imaginary_time_evolution", row.model)), "results.csv")
    with_results_lock(path) do
        isfile(path) || open(io -> println(io, join(keys(row), ",")), path, "w")
        open(io -> println(io, join(values(row), ",")), path, "a")
    end
end

function run_model(name, run)
    m = evolution_settings(name)
    dbetas = sort(round.(DBETA_FACTORS .* m.dbeta; digits = 6))
    βs = check_betas(m, dbetas)
    Ds = filter(<(m.D_evolve), DCES)
    layer = time_layers(m)
    near = findall(>=(OCTANT_FROM * m.beta_c), βs)
    octant_i = isempty(OCTANT_DIMS) ? Int[] : unique(vcat(first(near, OCTANT_NEAR), argmin(abs.(βs .- OCTANT_HIGH * m.beta_c))))
    Dref = max(DREF > 0 ? DREF : D_REF[name], m.D_evolve)
    refs = nothing                     # per contraction and index of β: the values of the reference
    # one method at one D and Δβ: the PEPOs, their values and the rows of the results file
    function rows(method, D, dbeta, build)
        Os = nothing
        try
            t = @elapsed Os = build()
            for (contraction, is) in (("BP", eachindex(βs)), ("octant", isapprox(dbeta, m.dbeta) ? octant_i : Int[])), i in is
                o, s, note = observe(m, Os[i]; contraction)
                ro, rs = refs === nothing ? (o, s) : refs[contraction, i]
                println(@sprintf("%s β %.4f %-9s D_CE %d Δβ %.5f %-6s: order %.5f (%+.1e), %s %.5f (%+.1e) %s", name, βs[i], method, D, dbeta, contraction, o, o - ro, second_name(m), s, s - rs, note))
                record((; run, model = name, method, D_CE = D, D_evolve = m.D_evolve, dbeta, beta = βs[i], contraction, order = o, second = s, second_name = second_name(m),
                          ref_order = ro, ref_second = rs, build_s = round(t; digits = 1), note))
                flush(stdout)
            end
        catch err
            @error "$name $method D_CE $D Δβ $dbeta failed" exception = (err, catch_backtrace())
        end
        return Os
    end
    for dbeta in dbetas
        t0 = time()
        evolved(D) = evolve_pepos(m, βs, layer, NoEnvTruncation(truncrank(D)); dbeta)
        if refs === nothing
            high = rows("reference", Dref, dbeta, () -> evolved(Dref))
            refs = Dict((contraction, i) => observe(m, high[i]; contraction)[1:2] for (contraction, is) in (("BP", eachindex(βs)), ("octant", octant_i)) for i in is)
            @info @sprintf("%s: reference at D %d with Δβ %g in %.0f s", name, Dref, dbeta, time() - t0)
            Dref == m.D_evolve || (high = nothing)
            GC.gc()
        else
            high = nothing
        end
        high = let known = high
            rows("evolved", m.D_evolve, dbeta, () -> known === nothing ? evolved(m.D_evolve) : known)
        end
        @info @sprintf("%s: evolution at D %d with Δβ %g done after %.0f s", name, m.D_evolve, dbeta, time() - t0)
        for method in METHODS, D in Ds
            method == "octant" && !model_has_octant(m) && continue
            occursin("_w", method) && !(D in WEIGHT_DCES) && continue
            rows(method, D, dbeta, () -> method == "double" ? [double_pepo(m, β, layer, D; dbeta) for β in βs] :
                                         step_alg(m, method, D) === nothing ? [cut_pepo(m, O, method, D, layer(0.0)) for O in high] :
                                         evolve_pepos(m, βs, layer, step_alg(m, method, D); dbeta))
        end
        @info @sprintf("%s: all methods with Δβ %g done after %.0f s", name, dbeta, time() - t0)
    end
    return nothing
end

function main()
    BLAS.set_num_threads(CORES)
    run = Dates.format(now(), "yyyymmdd_HHMM")
    for name in RUN_MODELS
        try
            run_model(String(name), run)
        catch err
            @error "$name stopped" exception = (err, catch_backtrace())
        end
        GC.gc()
    end
    return nothing
end

main()
