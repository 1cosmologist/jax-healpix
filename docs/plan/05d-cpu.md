# 05d · Scalar CPU assessment and experiment priorities

## Assessment

At [NSIDE 2048](../../benchmarks/results/s4_n2048_threads10/README.md),
blocked synthesis took 373.18 s against DUCC's 1.846 s on the same input.
The two calls averaged 2.85 and 9.02 busy cores respectively. JAX consumed
1,063 CPU seconds against 16.66 for DUCC, a **64× gap in CPU time**.
Even distributing that same JAX work perfectly over ten cores would take
about 106 s. This arithmetic illustrates the limit of scheduling alone.

Blocking cut warm synthesis wall time by about 21% relative to public JAX
while reducing average core use from 4.46 to 2.85. Blocked analysis took
318.83 s against DUCC's 1.729 s. Public analysis completed only its first
call, so a warm speedup cannot be inferred. These are single observations.
The [earlier profile](../../benchmarks/results/l7_profile/README.md)
implicates scale recovery, accumulation, reductions and state copies.
Their individual contributions at NSIDE 2048 remain unknown.

**Decision.** Optimize elapsed time and track total CPU seconds alongside
it. Use core utilization to explain changes. Keep the verified scalar
implementation as a control. Review the three results before carrying the
execution strategy into spin transforms.

## E1 Parallelize independent order blocks

**First question:** Can one JAX CPU device expose more parallel work
without increasing memory or CPU cost disproportionately?

In [the blocked latitude loop](../../src/jax_healpix/_latitude.py), keep
degrees sequential and evaluate independent order blocks in bounded groups.
Start with synthesis, 256-ring tiles, 128-order blocks and conditional
recovery. Compare group widths 1, 2 and 4 where enough blocks exist.
Try a batched map or vectorization over blocks. Keep state and output
local to each block and assemble once. For analysis, assign disjoint
packed coefficients to each block and preserve the ring reduction.
Avoid replicating a complete output per block.

Check whether batching turns chunk skips into masked work. Record padded
and executed degree steps, temporary bytes, CPU seconds and wall time.
Keep a batched schedule only where its elapsed-time improvement repeats.

## E2 Improve recurrence locality

**Second question:** Can we reduce CPU seconds per valid recurrence step?

Hold the schedule fixed at the best verified E1 setting, retaining the
original blocked control if E1 loses. Vary one working-set dimension at
a time. Start with 256, 128 and 64 rings per tile. Then compare ordinary
degree steps with unroll factors 2 and 4 at the best tile size. Preserve
the one-degree recurrence, scaling, parity and packed layout.

Inspect optimized HLO and profiles for state copies, accumulator traffic,
recovery and reductions. Smaller tiles can increase loop overhead and
repeated coefficient work. Compare CPU seconds per valid ring/order/degree
combination, elapsed time, compiler temporaries and compilation cost.
Keep only repeatable gains. Leave the separate two-degree recurrence
behind the [L5 accuracy check](05c-optimization-review.md#unresolved-numerical-discrepancies).

## E3 Balance orders across logical CPU devices

**Third question:** Does explicit partitioning improve on the best
single-device schedule after communication and assembly?

Run fresh processes with 1, 2, 4, 8 and 10 logical CPU devices using
`--xla_force_host_platform_device_count` before JAX initialization.
Verify the device count. Logical devices share CPU resources and do
not guarantee core affinity. Keep thread settings fixed and watch for
oversubscription.

Compare equal-width partitions with contiguous ranges balanced by the
cumulative sum of `lmax - m + 1` for orders 0 through mmax. Adjust for
block padding and measure the slowest partition. Use explicit JAX sharding
and include input distribution, replicated bytes, communication and final
assembly in the comparison. Report speedup relative to one device and
efficiency (speedup divided by device count). Retain the simpler schedule
if gains disappear in the composed transform.

## How to decide

- Follow the [shared checks](05-scaling.md#checks-for-every-experiment)
  and [validation contract](validation.md). Use identical seeded FP64
  inputs, public and blocked JAX controls, DUCC stages and full transforms,
  and healpy synthesis and uniform analysis. Keep implementation changes
  isolated. Record each decision and raw samples in the [tracker](tracker.md).
- Develop at NSIDE 128 and 256, confirm at 512 and reserve 2048 for
  promising candidates after memory preflight. Include full orders,
  truncated orders, M=0, incomplete blocks and batches. Check accuracy,
  adjoints and gradients in both directions before promotion.
- Separate lowering, compilation, first call, warm resident and host-to-host
  times. Record median and p95, process CPU seconds, average busy cores,
  compiler temporaries and measured peak memory where available.
  Use three warmups and 20 samples or five for expensive workloads.
  Repeat in fresh processes and investigate regressions above 5%.
- If CPU time remains high, profile specialized scale recovery, safe polar
  skipping and coefficient layout before further thread tuning. Consider
  tiled matrix multiplication for batches. A full northern FP64 Legendre
  table at NSIDE 2048 would require about 619 GB.
- Keep GPU profiling, bounded gradient memory and the unresolved numerical
  checks in [05c](05c-optimization-review.md) open. Evaluate a Pallas
  prototype against the portable control when an FP64 GPU profile warrants
  it. CPU results cannot predict GPU speed. Native backends would require
  revisiting the project's JAX-native goal. Apply [Q1](05-scaling.md#q1-qualify-the-composed-transform)
  separately to each workload before claiming parity.
