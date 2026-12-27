# Validation contract for every step

## Correctness

Use pytest with healpy-style test module names and parameterized cases. Use the specified conda Python with JAX_ENABLE_X64=1 and run the relevant test file with `python -m pytest -q`, then the full suite. Run separate processes for reduced precision and thread settings. Start with deterministic seed 1729, retain minimal failing inputs, and report versions and device. Compare each direction independently before round trips. Test public defaults, positional and keyword calls, return container, shape, dtype, mutation, warnings and invalid inputs. Keep reference tests offline with local data and checksums.

| Tier | Workloads |
|---|---|
| Per change | NSIDE 1, 2, 4, 8, 16 and valid non-power-of-two RING cases excluding NSIDE 3. L in 0, 1, 2N, 3N−1 where legal. M in 0, floor(L/2), L. Include odd limits and asymmetric inputs |
| Nightly | N = 32, 64, 128, 256. Scalar, spin 1/2/3, T/Q/U, batch 1 and 4, iterations 0 and 3 where applicable |
| Qualification | N = 512, 1024, 2048 and largest required production size. L = 2N and 3N−1. Run memory preflight, record skips or OOM. Include a high-degree single mode, random skies and a masked sky |

Here N is NSIDE, L is lmax and M is mmax. These are proposed starting gates. First record healpy versus DUCC and analytic errors by size. Freeze budgets before optimizing. Investigate disagreement instead of widening tolerances to match candidate output.

- Require exact integer, permutation, mask and sentinel placement. Compare circular angles modulo 2π. Separate boundary ties from ordinary samples. Check finiteness and reference NaN behavior explicitly.
- For unit-scale small FP64 cases begin with elementwise absolute 1e−12 plus relative 1e−11. For large transforms report per-component relative L2, maximum absolute error, worst index and errors by degree, order and latitude. Target relative L2 ≤ 1e−10 and maximum error ≤ 1e−9 times peak reference amplitude for nonzero fields. Check null leakage against the input's unit-scale control with an absolute bound. Test FP32 separately starting at 1e−5 relative L2 for small cases. Never use FP32 results to certify FP64.
- Compare round-trip residuals with the same reference algorithm and iteration count. HEALPix quadrature is approximate. Check analytic low modes, direct tiny sums and independent adjoint identities to catch shared errors. For real maps use the ordinary dot product and for packed alms use Re Σ conj(a) b with weight 1 at m=0 and 2 otherwise. Check normalized dot residual ≤ 1e−11 on small FP64 fixtures.
- For numerical kernels compare eager, compiled and batched outputs. Check JVP and VJP against directional differences and transpose identities in real coordinates on tiny examples. Test masks held fixed. Exclude discrete indices and host I/O from gradient claims. Inspect compiled traces for host callbacks.

## Performance and memory

For each task benchmark the named healpy equivalent with identical data, precision, flags, weights, iterations and thread budget. Where only an internal stage exists use DUCC stage timings, then measure that stage's impact on the full healpy equivalent. Include one-thread and tuned CPU baselines. Record actual CPU, GPU, driver, backend, library versions, thread environment and batch size. Verify the timed output first.

1. Separate plan creation, lowering/compilation, first execution, transfers and warm device execution. Synchronize inputs and all output leaves with block_until_ready. Time healpy wall clock on host-resident arrays. Include a separate end-to-end comparison starting and ending on host.
2. Warm up three times. Collect at least 20 synchronized samples for normal sizes and five for expensive cases. Report median, p95, throughput, peak live memory, compilation count and raw samples. Repeat close results across fresh processes. Include cache misses and repeated same-shape calls.
3. Publish ratios as candidate time divided by reference time. Gate a claim of no slowdown on median ≤ 1.0 for each declared primary workload against tuned healpy, with repeat runs and noise reported. Report CPU-to-CPU and GPU-to-CPU separately, including transfer costs and break-even reuse count. Compare DUCC separately to identify remaining headroom. No aggregate speedup can hide a failed case.
4. Start primary cases at N = 256, 512, 1024, L = 3N−1, M = L, FP64 scalar and polarized analysis and synthesis, plus representative pixel and spectrum calls. Agree on production hardware and workloads before release. Track regressions above 5% against previous accepted builds. Block parity claims on missing GPU evidence, accuracy failures, unexplained regressions or failed memory budgets.
