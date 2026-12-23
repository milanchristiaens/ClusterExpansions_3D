struct Cubic <: Lattice end

# QR decomposition
function QR_two_pepo_left(::Cubic, O1, O2, ind)
    pb = (1, ind)
    O1p = @timeit to "QR left: permute O1" permute(O1, (Tuple(setdiff(1:8, pb)), pb))
    _, Rb = @timeit to "QR left: left_orth O1" left_orth(O1p)
    pt = (2, ind)
    O2p = @timeit to "QR left: permute O2" permute(O2, (Tuple(setdiff(1:8, pt)), pt))
    _, Rt = @timeit to "QR left: left_orth O2" left_orth(O2p)
    M = @timeit to "QR left: contract Rt*Rb" begin
        @tensor M[-1 -2; -3 -4] := Rt[-3; 1 -1] * Rb[-4; 1 -2]
        M
    end
    Mp = @timeit to "QR left: permute M" permute(M, ((3, 4), (1, 2)))
    _, R = @timeit to "QR left: left_orth M" left_orth(Mp)
    return R
end

function QR_two_pepo_right(::Cubic, O1, O2, ind)
    pb = (1, ind)
    O1p = @timeit to "QR right: permute O1" permute(O1, (pb, Tuple(setdiff(1:8, pb))))
    Rb, _ = @timeit to "QR right: right_orth O1" right_orth(O1p)
    pt = (2, ind)
    O2p = @timeit to "QR right: permute O2" permute(O2, (pt, Tuple(setdiff(1:8, pt))))
    Rt, _ = @timeit to "QR right: right_orth O2" right_orth(O2p)
    M = @timeit to "QR right: contract Rt*Rb" begin
        @tensor M[-1 -2; -3 -4] := Rt[1 -1;-3] * Rb[1 -2;-4]
        M
    end
    Mp = @timeit to "QR right: permute M" permute(M, ((1, 2), (3, 4)))
    R, _ = @timeit to "QR right: right_orth M" right_orth(Mp)
    return R
end

# rot_invariance = true: one projector for all six legs (cubic symmetry); :layer: one for the four legs in the plane and one for UP and DOWN (the symmetry of a square layer);
# :axes: one per axis (only the reflections); false: PU and PD, ... are independent.
# Function used by rest of package, it takes the pair (lower layer, upper layer)
# multiplies them and returns one tensor with the original bond dimension together with error estimate
function approximate_state(
        A::Tuple{AbstractTensorMap{E1, S, 2, 6}, AbstractTensorMap{E2, S, 2, 6}},
        trunc_alg::NoEnvTruncation; rot_invariance::Union{Bool,Symbol} = false
    ) where {E1, E2, S <: ElementarySpace}
    # A complex layer and a real one (after the complex fallback of takagi_trunc, the real ΔO meets a complex O): we make both complex
    E1 === E2 || (A = (complex(A[1]), complex(A[2])))
    rot_invariance in (true, false, :layer, :axes) || throw(ArgumentError("rot_invariance must be true, false, :layer or :axes, got $rot_invariance"))
    proj = rot_invariance === false ? :svd : :takagi
    lattice = Cubic()
    
    PU, PD, ϵ_ud = @timeit to "projectors UP-DOWN (find_P1P2)" find_P1P2(lattice, A, 3, 6, trunc_alg.trscheme; proj)
    if rot_invariance === true
        PN = PE = copy(PU)
        PS = PW = copy(PD)
        ϵ = ϵ_ud
    else
        PN, PS, ϵ_ns = @timeit to "projectors NORTH-SOUTH (find_P1P2)" find_P1P2(lattice, A, 4, 7, trunc_alg.trscheme; proj)
        PE, PW, ϵ_ew = rot_invariance === :layer ? (copy(PN), copy(PS), ϵ_ns) :
            @timeit to "projectors EAST-WEST (find_P1P2)" find_P1P2(lattice, A, 5, 8, trunc_alg.trscheme; proj)
        ϵ = max(ϵ_ud, ϵ_ns, ϵ_ew)
    end
    Onew = @timeit to "stack and truncate: contraction (A1 A2 P*6)" begin
        @tensor opt = true Onew[-1 -2; -3 -4 -5 -6 -7 -8] := A[1][1 -2; 8 9 10 11 12 13] * A[2][-1 1; 2 3 4 5 6 7] * PU[2 8; -3] * PN[3 9; -4] * PE[4 10; -5] * PD[-6; 5 11] * PS[-7; 6 12] * PW[-8; 7 13]
        Onew
    end
    trunc_alg.verbosity > 1 && @info "approximate_state (cubic): truncation error = $ϵ"
    return Onew, ϵ
end