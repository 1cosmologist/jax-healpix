# 03 · Scalar Legendre transforms

The initial implementation is the accuracy reference. For the next work use
the [priority queue](05-scaling.md) and [latitude tasks](05a-latitude.md).
Keep the [operator contract](../latitude.md) fixed across implementations.

**Needs 01.** Deliver alm-to-ring-mode synthesis and its transpose for spin zero. Use the normalization of complex spherical harmonics at longitude zero.

1. Start at λ₀₀ = 1/√(4π). Generate the diagonal from the previous diagonal with factor −sinθ √((2m+1)/(2m)), then λₘ₊₁,ₘ = cosθ √(2m+3) λₘₘ. For ℓ ≥ m+2 use A(ℓ,m) = √((4ℓ²−1)/(ℓ²−m²)) and λℓₘ = A(ℓ,m)[cosθ λℓ₋₁,ₘ − λℓ₋₂,ₘ/A(ℓ−1,m)].
2. Scan degrees and contract immediately with coefficients or ring modes. Tile rings and orders. Keep consecutive states on a shared power-of-two scale and preserve tiny diagonal seeds through later growth. Handle zeros explicitly. Never allocate a ring × degree × order table. Keep weights outside this operator.

**Tests and exit** — Check individual normalized harmonics against SciPy sph_harm_y at φ=0 for small degrees. Compare both directions with DUCC alm2leg and leg2alm. Test m=0, m=ℓ, truncated M, parity across the equator, polar and near-turning-point cases, and degrees ≥1024 on selected rings. Verify finite recovery after tiny seeds, the transpose identity and gradients. Benchmark both stages against DUCC and report working-set growth. Hand 04 the phase, axes and normalization contract.
