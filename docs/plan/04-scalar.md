# 04 · First scalar HEALPix transforms

Follow the [optimization queue](05-scaling.md) for scheduling. Use the fastest
verified path for each direction, retaining a general fallback where required.
Record which variants were composed. An inconclusive experiment or missing
GPU does not block scalar correctness work. Return to Q1 for qualification.

**Needs 02 and 03.** Deliver RING scalar alm2map and uniform map2alm(iter=0). Mark other options pending in the ledger. Unsupported calls must fail clearly.

1. Compose latitude synthesis with longitude synthesis as S. Compose the reverse stages as the packed-real adjoint S*. Implement uniform analysis as (4π/12N²) S*. Infer L and M using healpy conventions, including default analysis L = 3N−1. Validate lengths and component dispatch outside the kernel.
2. Expose internal linear operators separately. Test the framework transpose in real coordinates. Account for the packed metric and JAX complex cotangent conventions before considering custom differentiation. Keep plans reusable for changed inputs.

**Tests and exit** — Adapt test_sphtfunc.py test_map2alm. Synthesize a₀₀ = √(4π) to ones and verify the recovered monopole. Test dipoles, individual real and imaginary high-m modes, random maps and impulses in both caps. Compare each direction with direct sums, DUCC and healpy with smoothing and weights disabled. Check scalar versus independent stacks, malformed inputs, JIT, gradients and round-trip residuals. Benchmark both healpy directions through N=128. Record latitude, longitude, gather and transfer costs separately for 05.
