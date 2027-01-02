# The PEPO of the classical Ising model and the value of an observable, for the tests of CTMRG3D and of the octants.
# They only need the environment and the traced PEPO, so a test can also look at an environment after a few steps.
const CE = ClusterExpansions
const RAM_GIB = 5                   # memory of the sliced contractions of the cube

# the traced O and the M of an observable, as in expectation_value
function O_and_M(PEPO, obs)
    @tensor O[-1 -2 -3 -4 -5 -6] := twist(PEPO, 2)[1 1; -1 -2 -3 -4 -5 -6]
    @tensor M[-1 -2 -3 -4 -5 -6] := twist(PEPO, 2)[1 2; -1 -2 -3 -4 -5 -6] * obs[2; 1]
    return flip(permute(O, ((), (1, 2, 3, 4, 5, 6))), [4 5 6]), flip(permute(M, ((), (1, 2, 3, 4, 5, 6))), [4 5 6])
end
onesite_value(env, O, M) = CE.contract_onesite_dispatch(env, M, RAM_GIB) / CE.contract_onesite_dispatch(env, O, RAM_GIB)

# classical Ising PEPO O[s s'; u n e d s w] = δ_{s s'} e^{h s} Π B[s, a], B = sqrt([[e^K, e^-K], [e^-K, e^K]]), exact with bond dimension 2 in every direction (K = 0: rank-one, uncoupled bond).
# CTMRG3D needs the same virtual space on all six legs, so uncoupled directions also have dimension 2.
function bondmat(K)
    λ, V = eigen(Symmetric([exp(K) exp(-K); exp(-K) exp(K)]))
    return V * Diagonal(sqrt.(max.(λ, 0.0))) * V'
end
function ising_pepo(Kz, Ky, Kx, h)
    Bz, By, Bx = bondmat(Kz), bondmat(Ky), bondmat(Kx)
    arr = zeros(2, 2, 2, 2, 2, 2, 2, 2)
    for σ in 1:2, u in 1:2, n in 1:2, e in 1:2, d in 1:2, s in 1:2, w in 1:2
        arr[σ, σ, u, n, e, d, s, w] = exp(h * (σ == 1 ? 1.0 : -1.0)) * Bz[σ, u] * Bz[σ, d] * By[σ, n] * By[σ, s] * Bx[σ, e] * Bx[σ, w]
    end
    return TensorMap(arr, ℂ^2 ⊗ (ℂ^2)', ℂ^2 ⊗ ℂ^2 ⊗ ℂ^2 ⊗ (ℂ^2)' ⊗ (ℂ^2)' ⊗ (ℂ^2)')
end
sz = TensorMap(Float64[1 0; 0 -1], ℂ^2 ← ℂ^2)
