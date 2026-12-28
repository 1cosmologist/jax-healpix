# 05c · Scalar optimization review and next experiments

**Decision.** [Step 04](04-scalar.md) has established the
[composed baseline](../../benchmarks/results/s4_scalar/README.md). Latitude
dominated the measured warm CPU stage execution. Longitude was competitive
with DUCC on the measured full-map N=256 and 512 workloads, but compilation
was expensive. The strongest identified memory opportunity is the existing
latitude transpose.

## What round one established

[P0](../../benchmarks/results/p0_baseline/README.md) captured `168bcac` plus
the then-uncommitted general latitude implementation. The new baseline
includes the retained paths and isolated experiments. The agents reported
375 passing tests and three expected failures in the final F3 suite.

The tables show **warm stage medians in milliseconds** on Apple M1 Max CPU,
FP64, L=M=3N−1. DUCC used one thread. Actual JAX worker count is unknown.
Each row compares the same operation within an experiment. Stage timings
cannot establish end-to-end healpy or GPU performance.

| Experiment and direction | N | Control | Candidate | Candidate / DUCC |
|---|---:|---:|---:|---:|
| L1 general → paired synthesis | 512 | 15,284 | 9,117 | 31.39 |
| L1 general → paired transpose | 512 | 18,093 | 8,762 | 37.63 |
| L4 paired rectangular → blocked with conditional scaling, synthesis | 256 | 1,440 | 790 | 19.31 |
| L4 paired rectangular → blocked with conditional scaling, transpose | 256 | 1,063 | 729 | 22.58 |
| F2 on-demand → resident phase table, analysis | 512 | 19.787 | 14.410 | 0.45 |
| F2 on-demand → resident phase table, synthesis | 512 | 35.550 | 30.418 | 0.96 |

### Latitude

- [L1](../../benchmarks/results/l1_pairing/README.md) supports hemisphere
  pairing in both directions. [L2](../../benchmarks/results/l2_blocks/README.md)
  found severe regressions for M=0 with large blocks.
  [L4](../../benchmarks/results/l4_scaling/README.md) found repeat gains
  for 128-order blocks with conditional scaling at N=128 and 256. The
  N=256 repeat took 802/752 ms (synthesis/transpose). Conditional scaling
  alone slowed the N=128 rectangular transpose. The combined N=512 case
  remains unmeasured.
- [L3](../../benchmarks/results/l3_coefficients/README.md) rejected stored
  coefficients after gains failed to repeat. [L7](../../benchmarks/results/l7_profile/README.md)
  found little time in coefficient square roots. Only 36 of 768 recovery
  decisions bypassed `ldexp` at N=128. Parity accumulation, ring reductions
  and recurrence-state copies also appeared in the trace. Events overlap,
  so their durations cannot be summed into wall-time shares.
- L7 found **369 MB vs 3 MB** of compiler temporaries at N=64 for input
  autodiff versus the explicit transpose. Whole-transform checkpointing
  gave no reduction. Angle autodiff required 1.70 GB at N=64 and an
  estimated 7.72 GB at N=128 (compile only). Peak live memory is unknown.
  The transpose has been tested separately. No custom derivative is active.

### Longitude

- [F1](../../benchmarks/results/f1_real_fft/README.md) selected real analysis
  and complex synthesis. Real analysis cut the initial N=256/512 medians by
  39%/36%. Real synthesis regressed in both fresh repeats.
- [F2](../../benchmarks/results/f2_geometry/README.md) improved repeated calls
  in both directions. At N=512 the table cost 12.6 MB and 275 ms to prepare.
  Setup alone amortized after roughly 52 analysis or 54 synthesis calls,
  versus 391 or 279 at N=256. Compilation with the table still took
  4.55/12.94 s at N=512. Measure cold and warm use separately.

## Unresolved numerical discrepancies

Both controls also failed. The cause remains open. Preserve the fixtures,
global budgets and stricter elementwise checks. Investigate with independent
high-precision references before accepting either algorithm.

| Evidence | Observation | Next check and reopening condition |
|---|---|---|
| [L5](../../benchmarks/results/l5_paired_recurrence/README.md) | Near the pole, L=3071, M=0, relative L2 was 2.015e−10 for the two-degree recurrence and 1.993e−10 for the original. Limit 1e−10. | Compare the angle, cosine, normalized seeds and values by degree against an independent Legendre evaluation. Reopen L6 only after L5 passes. |
| [F3](../../benchmarks/results/f3_bluestein/README.md) | Shifted length 1028, M=2061, pixel 654. Absolute errors were 2.508e−12 for Bluestein and 2.463e−12 for the exact FFT. Both passed global budgets and failed the elementwise check. | Compare a direct high-precision sum before and after phase rotation and alias folding. Repeat both padding lengths. Reopen F4 only after F3 passes. |

L6 and F4 were skipped. Neither has a measured performance result.

## Follow-up work

The [NSIDE 2048 assessment and E1–E3 plan](05d-cpu.md) supersede the
ordering below. These checks remain open. Use the new CPU experiments to
select candidates for larger composed benchmarks.

1. **Extend the composed baseline.** Step 04 recorded its inputs, versions,
   path choices and raw samples. After memory preflight repeat at N=256 and
   test the combined latitude candidate at N=512. Keep M=0 and
   truncated orders as regression controls. Numerical investigations above
   can proceed independently of integration.
2. **Bound gradient memory.** Once the composed adjoint passes, compare
   ordinary autodiff with a separately validated input rule using the
   conjugated transpose and correct packed weights. Start at N=8–64.
   Check JVP, VJP, finite differences, batches and independent angle
   derivatives. Measure time, compiler temporaries and peak live bytes
   separately. Extend sizes only after preflight. Verify quadratic storage
   at fixed batch before claiming scalable gradients.
3. **Collect FP64 GPU evidence early.** Profile the unchanged 04 baseline
   as soon as hardware is available. Record launches, transfers, memory
   traffic, occupancy and compilation separately from CPU measurements.
   Use the profile to decide whether recurrence fusion merits a prototype.
   Keep portable JAX as the control. Defer Pallas until a measured bottleneck
   justifies it.
4. **Reduce scaling work.** First derive safe bounds for bypassing exponent
   recovery. Separately test smaller recovery groups against the L4 path.
   Count fallback decisions and measure both directions, including predicate
   overhead. Retain subnormal, mixed-scale, polar and degree-2700 recovery
   tests. Reprofile before changing recurrence state movement or reductions.
5. **Revisit conditional experiments.** If L5 passes, benchmark L6 against
   the best verified one-degree implementation. If F3 passes and compilation
   still dominates cold calls, compare F4 compilation, padding, memory and
   warm execution against exact FFTs. Defer further coefficient plans and
   warm FFT tuning unless new profiles change the priorities.
6. **Qualify each workload under [Q1](05-scaling.md#q1-qualify-the-composed-transform).**
   Compare both directions to healpy at N=256, 512, 1024 and larger after
   preflight. Report one-thread and tuned CPU and FP64 GPU separately.
   Require repeated median candidate/reference ≤1 for each parity claim,
   passing accuracy and memory checks, and investigation of regressions
   above 5%. Leave missing evidence open.

Use the [shared experiment rules](05-scaling.md#checks-for-every-experiment)
for each change. Record the control, candidate, raw evidence and decision
in the [tracker](tracker.md). Keep the simpler path when gains fail to repeat.
