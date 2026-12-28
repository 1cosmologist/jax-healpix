# 04 · First scalar HEALPix transforms

**Needs 02 and 03.** Start from commit `0c84971`, which includes the
[round one optimizations](05c-optimization-review.md). Deliver the first
end-to-end FP64 RING scalar transforms and a reproducible comparison with
healpy. Keep GPU qualification, new recurrence algorithms and custom
differentiation in the next round. The L5 and F3 failures block their
dependent experiments only.

## 04.1 · Compose the operators

1. In `sphtfunc`, expose scalar `alm2map` and uniform `map2alm(iter=0)`
   through the package API. Follow healpy's argument order, packed length
   inference, shape and return conventions. Set analysis L to 3N−1 when
   omitted and M to L unless specified. Validate lengths, limits and
   component dispatch outside the compiled kernel. Distinguish independent
   scalar stacks from polarized inputs.
2. Preserve the healpy iteration default in the public contract. Reject
   unsupported requests clearly, including nonzero iterations, polarization,
   smoothing and extra weights. Never silently substitute uniform analysis.
   Document the supported subset and pending behavior in the
   [compatibility ledger](../compatibility.md).
3. Keep synthesis S and its unweighted packed-real adjoint S* separately
   callable internally. Connect the stages through complex ring modes with
   trailing shape `(4*N-1, M+1)`, preserving leading batch axes. Apply the
   pixel area **once**, outside both stages, so analysis is (4π/(12N²)) S*.
   Keep references and host callbacks out of compiled kernels.

| Direction | First stage | Second stage |
|---|---|---|
| Synthesis S | `healpix_alm_to_modes` | `modes_to_map` with complex inverse FFT |
| Adjoint S* | `map_to_modes` with real FFT | `healpix_modes_to_alm` |

## 04.2 · Select existing paths

Keep all tuning private. Reuse [latitude](../../src/jax_healpix/_latitude.py)
and [longitude](../../src/jax_healpix/_longitude.py) without changing their
general defaults.

- **Control and fallback.** Use hemisphere pairing, 256-ring tiles,
  `order_block_size=None` and `scaling_fast_path=False`. Keep the one-degree
  recurrence and on-demand coefficients. Preserve the general arbitrary-angle
  operators for independent checks and angle derivatives.
- **Candidate.** For FP64 CPU N=128 and 256 with L=M=3N−1, compare
  `order_block_size=128` and `scaling_fast_path=True` together against the
  control. Select by direction after the composed benefit repeats and
  correctness holds. Keep the fallback for M=0, truncated orders, untested
  sizes and backends. Record N=256 as pending until measured in Q1 if needed.
- **Reuse.** Start with the existing FFT defaults and no table. Measure an
  explicit device-resident `_phase_table` separately with changed inputs at
  fixed N, M and dtype. Report setup, bytes and break-even calls. Keep a
  one-shot path without table construction and avoid a global cache.
- Leave coefficient plans, the two-degree recurrence, Bluestein and batched
  polar FFTs out of both configurations.

## 04.3 · Verify the composition

Follow the [validation contract](validation.md), including the specified
conda environment, x64, offline references and exclusion of NSIDE 3.
Adapt healpy's `test_sphtfunc.py` cases. Run focused tests and the full suite.

- Compare **each direction** with small direct sums, DUCC and healpy
  (`alm2map` without smoothing and `map2alm(iter=0)` without extra weights).
  Check a₀₀ = √(4π) gives ones and recovers the monopole. Include dipoles,
  real and imaginary high-m modes, cap and equator impulses, seeded maps and
  alms, odd limits, M=0 and partial M. Report round-trip residuals separately.
- Exercise both paths, with and without table reuse, on small fixtures
  including ragged blocks. Check eager execution, JIT, changed values,
  independent stacks, dtype, input preservation and malformed calls.
- Verify the real adjoint identity with weight one for m=0 and two for m>0
  in the real part of the packed complex inner product. Ignore imaginary
  m=0 in synthesis. Check the unweighted identity and area factor separately.
  Compare JAX JVP/VJP with real-coordinate transposes and finite differences
  on small inputs, accounting for complex cotangents. Require FP64 adjoint
  residual ≤1e−11. Save these checks for the later input-gradient rule.

## 04.4 · Benchmark and exit

Benchmark both public calls through N=128, including the full-order N=128
comparison. Use the [shared timing rules](05-scaling.md#checks-for-every-experiment).
Hold FFT and phase settings fixed when comparing latitude paths, then vary
table reuse alone. Match inputs, limits and thread settings to healpy.
Measure the composed call directly. Record lowering, compilation, first call,
warm resident and host-to-host median/p95, transfers and memory. Profile
latitude, longitude and gather costs separately where possible.

Close 04 when the supported API, correctness and adjoint checks pass and the
[tracker](tracker.md) links raw comparisons, chosen paths by workload,
commands, known failures and missing measurements. Document public functions
and internal conventions. Hand the composed baseline to the
[next round](05c-optimization-review.md#next-round) and
[Q1](05-scaling.md#q1-qualify-the-composed-transform) for larger sizes,
memory, tuned CPU and GPU qualification. Step 04 establishes correctness
and baseline timings. Performance parity requires Q1 evidence.
