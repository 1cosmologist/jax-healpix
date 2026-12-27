# 06 · Polarization, spin and derivatives

**Needs 04 and the scaling design from 05.** Reuse geometry and FFTs. Implement and review these slices separately.

1. Use normalized spin harmonics from Wigner small-d functions. Establish signs and component mixing with a tiny independent low-degree Wigner sum. Implement stable scaled recurrences starting at ℓ = max(m, |s|), combining ±s to map gradient/curl coefficients to pairs of real maps. Derive the transpose. Check reflection swaps before enabling parity shortcuts.
2. Expose alm2map_spin and map2alm_spin. Match healpy's spin-zero negative scalar convention for both components. Combine scalar T with spin-2 E/B for T/Q/U. Distinguish pol=False independent scalar fields. Keep spin analyses uniterated at this stage.
3. Implement alm2map_der1 with map, θ derivative and (sinθ)⁻¹ φ derivative. Validate the spin-1 scaling and sign independently.

**Tests and exit** — Mirror test_spinfunc.py precomputed examples, test_spin0, test_der1 and test_sphtfunc.py polarization cases. Test spins 0, 1, 2, 3, forbidden low degrees, pure E, pure B, pure T, odd/even parity, truncated M and isolated complex modes. Compare with DUCC synthesis, adjoint_synthesis and synthesis_deriv1 plus analytic dipole derivatives. Measure leakage relative to healpy, including finite quadrature effects. Check adjoints, JIT, batching and gradients per component. Benchmark healpy spin transforms, polarized alm2map, map2alm(iter=0) and derivatives.
