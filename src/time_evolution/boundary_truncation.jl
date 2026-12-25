# Truncation of a cube-symmetric 3D PEPO in the environment of its boundary PEPS ψ (from the vbPEPS). If we cut one vertical bond between two layers open, everything above it is ψ and everything below it is ψ again.
# So the bond matrix is the density matrix of one site of ψ, and we keep its D largest eigenvectors. With the cube symmetry the same directions hold for all six legs.

# The density matrix (trace 1) of the physical leg of one site of ψ[p, N, E, S, W], with the CTMRG environment of ⟨ψ|ψ⟩ of bond dimension χenv.
function boundary_density_matrix(ψ::AbstractArray{<:Real,5}; χenv::Int = 24, tol = 1.0e-9, maxiter::Int = 500)
    χ = ComplexSpace(size(ψ, 2))
    peps = InfinitePEPS(TensorMap(ψ / norm(ψ), ComplexSpace(size(ψ, 1)) ← χ ⊗ χ ⊗ χ' ⊗ χ'))
    env, = PEPSKit.leading_boundary(CTMRGEnv(ones, Float64, peps, ComplexSpace(χenv)), peps; tol, maxiter, trunc = truncrank(χenv), verbosity = 0)
    ρ = convert(Array, PEPSKit.reduced_densitymatrix([CartesianIndex(1, 1)], peps, env))
    ρ = real(ρ + transpose(ρ)) / 2
    return ρ / tr(ρ)
end

# O with every leg truncated to D (flip: average over the two signs of the order parameter). Returns (O, discarded weight, ρ)
function truncate_boundary(O::AbstractTensorMap{T,S,2,6}, ψ, D::Int; flip = nothing, kwargs...) where {T<:Real,S}
    dim(domain(O)[1]) == size(ψ, 1) || throw(DimensionMismatch("the physical leg of ψ ($(size(ψ, 1))) is not the vertical leg of O ($(dim(domain(O)[1])))"))
    ρ = _average_signs(boundary_density_matrix(ψ; kwargs...), O, flip)
    P, disc = _leading_directions(ρ, D)
    return _cut_legs(O, P), disc, ρ
end
