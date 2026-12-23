# Supertype of the truncation algorithms for the approximation of the product of two
# PEPOs (approximate_state); NoEnvTruncation is the only one
abstract type EnvTruncation end

abstract type Lattice end

struct Square <: Lattice end

struct NoEnvTruncation <: EnvTruncation
    trscheme::MatrixAlgebraKit.TruncationStrategy
    verbosity::Int
    rot_invariance::Bool
end

function NoEnvTruncation(trscheme::MatrixAlgebraKit.TruncationStrategy;
    verbosity::Int = 0, rot_invariance::Bool = false)
    NoEnvTruncation(trscheme, verbosity, rot_invariance)
end


# Find the pair of oblique projectors acting on the indices p1 of A1 and p2 of A2
# P1 : V1 ⊗ V2 ← χ        (codomain = left legs, domain = middle bond)
# P2 : χ ← W1 ⊗ W2        (codomain = middle bond, domain = right legs)
# All non dual
#=
       ┌──┐           ┌──┐
 V1 ─◄─┤  │           │  ├─◄─ W1
       │P1├─◄── χ ──◄─┤P2│
 V2 ─◄─┤  │           │  ├─◄─ W2
       └──┘           └──┘
=#

# Transpose of X: A ← B as a map B ← A on the same (non-dual) spaces, keeping the order of the legs
# permute(X, (domainind(X), codomainind(X))) swaps the codomain and domain groups, keeping the order inside each group. Each leg keeps its arrow (outgoing vs. ingoing), so its space is dualised. The result is B' ← A'.
# flip(..., 1:numind) reverses the arrow on every leg (applying the matching isomorphism), so every space becomes non-dual again. The result is B ← A.
#=
        ┌───┐            ┌───┐
 W1' ─►─┤   │            │   ├─►─ V1'
        │P2ᵖ├─►── χ' ──►─┤P1ᵖ│
 W2' ─►─┤   │            │   ├─►─ V2'
        └───┘            └───┘
 P2ᵖ : W1'⊗W2' ← χ'      P1ᵖ : χ' ← V1'⊗V2'

       ┌───┐           ┌───┐
 W1 ─◄─┤   │           │   ├─◄─ V1
       │P2ᵀ├─◄── χ ──◄─┤P1ᵀ│
 W2 ─◄─┤   │           │   ├─◄─ V2
       └───┘           └───┘
 P2ᵀ : W1⊗W2 ← χ      P1ᵀ : χ ← V1⊗V2
=#
transpose_flip(X) = flip(permute(X, (domainind(X), codomainind(X))), Tuple(1:numind(X)))

# Takagi factorisation of a symmetric mat = transpose_flip(mat) as mat ≈ W * S * transpose_flip(W),
# with W an isometry and S ≥ 0 the (truncated) singular values.
# A real mat keeps a real W if that is possible (Z = 1 below, i.e. the kept part of mat has no negative eigenvalues; for the 3D Ising CE PEPOs
# this holds over the whole time evolution); otherwise we warn and continue with complex numbers (tol = relative tolerance of that test).
function takagi_trunc(mat; trunc, tol::Real = 1.0e-10)
    # Take the SVD: M = USV†
    U, S, Vᴴ, ϵ = svd_trunc(mat; trunc)
    # We also know that: M=M^T=(USV†)^T=V̄ S Uᵀ (second SVD of M)
    # SVD is unique up to isometry Z that mixes vectors with same singular values: V̄ = U Z
    V̄ = transpose_flip(Vᴴ)

    # Real mat: if V̄ = U (Z = 1), then M = U S Uᵀ and W = U is real
    if scalartype(mat) <: Real
        norm(V̄ - U) <= tol * norm(U) && return U, S, ϵ
        @warn "takagi_trunc: no real Takagi factor (Z ≠ 1: mat has a negative eigenvalue), we continue with complex numbers"
        U, V̄ = complex(U), complex(V̄)
    end

    # For symmetric mat, conj(V) = U * Z with Z a symmetric unitary commuting with S
    # So: Z = U† V̄. (because U^+ U = 1)
    Z = U' * V̄

    # Now substitute: M = U S V† = U S V̄ᵀ = U S Zᵀ Uᵀ = U S Z Uᵀ
    # And now we split Z symmetrically: S Z = √Z S √Z (S and Z commute)
    # M = (U√Z) S (U√Z)ᵀ = W S Wᵀ
    # The eigenvalues of Z are often exactly -1 (a negative eigenvalue of mat), on the branch cut of the square root, where rounding picks +i or -i and √Z is no longer
    # symmetric. So we turn the cut away: √Z = e^{iφ/2} √(e^{-iφ} Z).
    φ = real(scalartype(mat))(1)
    W = U * (cis(φ / 2) * sqrt(cis(-φ) * Z))
    return W, S, ϵ
end

# From the two R factors, build the pair (P1, P2), that compresses the doubled bond to the allowed size
function oblique_projector(R1, R2, trunc; proj = :svd)
    mat = @timeit to "oblique projector: R1*R2" R1 * R2
    if proj == :takagi
        W, S, ϵ = @timeit to "oblique projector: takagi_trunc" takagi_trunc(mat; trunc)
        P1, P2 = @timeit to "oblique projector: build P1 P2" begin
            P2 = inv(sqrt(S)) * W' * R1
            P1 = transpose_flip(P2) # = R2 * conj(W) * inv(sqrt(S)) when R2 = transpose_flip(R1)
            (P1, P2)
        end
    elseif proj == :svd
        U, S, Vt, ϵ = @timeit to "oblique projector: svd_trunc" svd_trunc(mat; trunc)
        P1, P2 = @timeit to "oblique projector: build P1 P2" begin
            P1 = R2 * adjoint(Vt) * inv(sqrt(S))
            P2 = inv(sqrt(S)) * adjoint(U) * R1
            (P1, P2)
        end
    elseif proj == :eig
        D, V, ϵ = @timeit to "oblique projector: eig_trunc" eig_trunc(mat; trunc)
        P1, P2 = @timeit to "oblique projector: build P1 P2" begin
            D = complex(D)
            P1 = R2 * V * inv(sqrt(D))
            P2 = inv(sqrt(D)) * adjoint(V) * R1
            (P1, P2)
        end
    end
    return P1, P2, ϵ
end

function QR_two_pepo_left(::Square,O1,O2,ind)
    pb = (1,ind)
    _, Rb= left_orth(permute(O1,(Tuple(setdiff(1:6, pb)),pb)))
    pt = (2,ind)
    _, Rt= left_orth(permute(O2,(Tuple(setdiff(1:6, pt)),pt)))
    @tensor M[-1 -2; -3 -4] := Rt[-3; 1 -1] * Rb[-4; 1 -2]
    _, R = left_orth(permute(M, ((3,4),(1,2))))
    return R
end

function QR_two_pepo_left(::Square,O,ind)
    _, R= left_orth(permute(O,(Tuple(setdiff(1:6, ind)),(ind,))))
    return R
end

function QR_two_pepo_left(::Square,ψ::AbstractTensorMap{E,S,1,4},O::AbstractTensorMap{E,S,2,4},ind) where {E,S}
    pb = (1,ind-1)
    _, Rb= left_orth(permute(ψ,(Tuple(setdiff(1:5, pb)),pb)))
    pt = (2,ind)
    _, Rt= left_orth(permute(O,(Tuple(setdiff(1:6, pt)),pt)))
    @tensor M[-1 -2; -3 -4] := Rt[-3; 1 -1] * Rb[-4; 1 -2]
    _, R = left_orth(permute(M, ((3,4),(1,2))))
    return R
end

function QR_two_pepo_right(::Square,O1,O2,ind)
    pb = (1,ind)
    Rb, _ = right_orth(permute(O1, (pb, Tuple(setdiff(1:6,pb)))))
    pt = (2,ind)
    Rt, _ = right_orth(permute(O2, (pt, Tuple(setdiff(1:6,pt)))))
    @tensor M[-1 -2; -3 -4] := Rt[1 -1;-3] * Rb[1 -2;-4]
    R, _ = right_orth(permute(M, ((1,2),(3,4))))
    return R
end

function QR_two_pepo_right(::Square,O,ind)
    R, _ = right_orth(permute(O, ((ind,), Tuple(setdiff(1:6,ind)))))
    return R
end

function QR_two_pepo_right(::Square,ψ::AbstractTensorMap{E,S,1,4},O::AbstractTensorMap{E,S,2,4},ind) where {E,S}
    pb = (1,ind-1)
    Rb, _ = right_orth(permute(ψ, (pb, Tuple(setdiff(1:5,pb)))))
    pt = (2,ind)
    Rt, _ = right_orth(permute(O, (pt, Tuple(setdiff(1:6,pt)))))
    @tensor M[-1 -2; -3 -4] := Rt[1 -1;-3] * Rb[1 -2;-4]
    R, _ = right_orth(permute(M, ((1,2),(3,4))))
    return R
end

function QR_two_pepo(lattice,A,ind;side=:left)
    if side==:left
        return QR_two_pepo_left(lattice,A...,ind)
    elseif side==:right
        return QR_two_pepo_right(lattice,A...,ind)
    else
        @error "side shoulde be :left or :right"
    end
end

# compute the two R matrices for a pair of opposite legs (N/S or E/W)
function R1R2(lattice, A, ind1, ind2; check_space=true)
    RA1 = QR_two_pepo(lattice,A,ind1);
    RA2 = QR_two_pepo(lattice,A,ind2;side=:right);
    if check_space
        if domain(RA1) != codomain(RA2)
            @error "space mismatch"
        end
    end
    return RA1, RA2
end

# computes the projector pair P1, P2 for one bond direction
# We write the big expensive object as the full contraction of two halves:
# Left half: M1 = Q1 R1 (QR on left half)
# Right half: M2 = L2 Q2 (LQ on right half, ind2, R2=L2)
# Full tensor: M = M₁ M₂ = Q₁ (R₁ R₂) Q₂, where svd(M) = Q₁ · svd(R₁R₂) · Q₂
function find_P1P2(lattice, A, ind1, ind2, trunc; check_space=true, proj = :svd)
    if proj == :takagi
        # For symmetric tensors, the LQ on ind2 equals the transposed QR on ind1 up to a gauge, which is fixed here
        R1 = @timeit to "find_P1P2: QR left only (takagi)" QR_two_pepo(lattice, A, ind1)
        R2 = @timeit to "find_P1P2: transpose_flip" transpose_flip(R1)
    else
        R1, R2 = @timeit to "find_P1P2: QR left + QR right (R1R2)" R1R2(lattice, A, ind1, ind2; check_space = check_space)
    end
    return @timeit to "find_P1P2: oblique_projector" oblique_projector(R1, R2, trunc; proj)
end

function approximate_state(
    A::Tuple{AbstractTensorMap{E,S,2,4},AbstractTensorMap{E,S,2,4}},
    trunc_alg::NoEnvTruncation; rot_invariance::Bool = false
) where {E,S<:ElementarySpace}
    proj = rot_invariance ? :takagi : :svd
    lattice = Square()
    PN,PS,ϵv = find_P1P2(lattice,A,3,5,trunc_alg.trscheme; proj);
    if rot_invariance
        PE = copy(PN)
        PW = copy(PS)
        ϵh = ϵv
    else
        PE,PW,ϵh = find_P1P2(lattice,A,4,6,trunc_alg.trscheme; proj);
    end
    @tensor opt=true Onew[-1 -2; -3 -4 -5 -6] := A[1][1 -2; 7 8 9 10] * A[2][-1 1; 3 4 5 6] * PN[3 7; -3] * PE[4 8; -4] * PS[-5; 5 9] * PW[-6; 6 10]
    return Onew, maximum([ϵv,ϵh])
end

function approximate_state(
    A::Tuple{AbstractTensorMap{E,S,1,4},AbstractTensorMap{E,S,2,4}},
    trunc_alg::NoEnvTruncation; rot_invariance::Bool = false
) where {E,S<:ElementarySpace}
    proj = rot_invariance ? :takagi : :svd
    lattice = Square()
    PN,PS,ϵv = find_P1P2(lattice,A,3,5,trunc_alg.trscheme; proj);
    if rot_invariance
        PE = copy(PN)
        PW = copy(PS)
        ϵh = ϵv
    else
        PE,PW,ϵh = find_P1P2(lattice,A,4,6,trunc_alg.trscheme; proj);
    end
    @tensor opt=true Onew[-1; -3 -4 -5 -6] := A[1][1; 7 8 9 10] * A[2][-1 1; 3 4 5 6] * PN[3 7; -3] * PE[4 8; -4] * PS[-5; 5 9] * PW[-6; 6 10]
    return Onew, maximum([ϵv,ϵh])
end

function approximate_state(
    A::AbstractTensorMap{E,S,2,4},
    trunc_alg::NoEnvTruncation; rot_invariance::Bool = false
) where {E,S<:ElementarySpace}
    proj = rot_invariance ? :takagi : :svd
    lattice = Square()
    PN,PS,ϵv = find_P1P2(lattice,(A,),3,5,trunc_alg.trscheme; proj);
    if rot_invariance
        PE = copy(PN)
        PW = copy(PS)
        ϵh = ϵv
    else
        PE,PW,ϵh = find_P1P2(lattice,(A,),4,6,trunc_alg.trscheme; proj);
    end
    @tensor opt=true Onew[-1 -2; -3 -4 -5 -6] := A[-1 -2; 1 2 3 4] * PN[1; -3] * PE[2; -4] * PS[-5; 3] * PW[-6; 4]
    return Onew, maximum([ϵv,ϵh])
end
