# L7 latitude profile and gradient memory

The profiled candidate uses the explicit HEALPix hemisphere-paired path with
order blocks of 128, 256-ring tiles, conditional scale recovery and on-demand
coefficients. The control uses the paired rectangular scan with original
scale recovery. Both retain complex m=0, RING order and unweighted synthesis
and transpose. The general arbitrary-theta operators remain the fallback for
independent angles and their derivatives. There is no automatic selection:
the rectangular transpose regressed with conditional recovery at N=128,
and N=512/GPU qualification remains open. The two-degree recurrence remains
unqualified after the [L5 near-pole failure](../l5_paired_recurrence/README.md).

The [source snapshot](candidate_sources.tar.gz) overlays the L4 candidate
snapshot in a clean P0 checkout; SHA-256:
`6cb57811d7ef8501b789f7e9328157aab419409eda28c1f2f1ef8b2d62d30489`.
All runs used the P0 Apple M1 Max CPU, conda Python, JAX 0.9.0.1, x64,
seed 1729, L=M=3N−1 and one-thread OMP/OPENBLAS settings; actual JAX worker
counts are unknown. The latitude profile checks both directions against DUCC
0.37.1 with one thread. It is not a full healpy transform measurement.

```sh
export JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
PYTHON=/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python
OUT=$(mktemp -d /private/tmp/jax-healpix-l7.XXXXXX)
"$PYTHON" benchmarks/latitude_profile.py --nside 128 --order-block-size 128 --output-dir "$OUT/profile128"
"$PYTHON" benchmarks/summarize_latitude_profile.py --profile-dir "$OUT/profile128" --output "$OUT/profile128/trace_summary.json"
"$PYTHON" benchmarks/latitude_gradient_memory.py --nside 64 --order-block-size 128 --samples 20 --output "$OUT/gradient64.json"
"$PYTHON" benchmarks/latitude_gradient_memory.py --nside 128 --order-block-size 128 --compile-only --hlo-dir "$OUT/gradient128_hlo" --output "$OUT/gradient128.json"
"$PYTHON" -m pytest -q -p no:cacheprovider
```

## Warm CPU profile

[profile.json](profile.json) contains accuracy and compilation diagnostics;
[cpu_trace.json.gz](cpu_trace.json.gz) and [trace_summary.json](trace_summary.json)
contain two synchronized instrumented calls per direction and variant.
[hlo_text.tar.gz](hlo_text.tar.gz) retains optimized HLO, including gradient
programs. Use the independent [L4 timing records](../l4_scaling/README.md)
for latency: at N=256 the B=128 conditional candidate was 0.790/0.729 s
versus 1.120/1.066 s for the same block size with original recovery, and
0.802/0.752 versus 1.115/0.992 s in the repeat (synthesis/transpose).
Compared with the N=256 paired rectangular control the first candidate run
was 0.790/0.729 versus 1.440/1.063 s. These are independent processes;
candidate/DUCC ratios in the candidate run were 19.31/22.58.

The following are sums of named CPU HLO-event durations across the two
instrumented candidate calls. They can overlap or nest, and do not form an
exclusive wall-time breakdown. Optimized HLO links the named events to the
operations shown; fusion prevents a precise attribution of every suboperation.

| Observed operation | Synthesis events | Transpose events |
|---|---:|---:|
| `ldexp` fallback fusion | 75.331 ms, 1,464 | 90.212 ms, 1,464 |
| Parity accumulator fusions | 40.253 and 39.767 ms, 1,536 each | — |
| Ring multiplication | — | 40.153 ms, 1,536 |
| Ring-reduction window | — | 17.014 ms, 1,536 |
| Packed coefficient gather | 9.935 ms, 1,536 | — |
| Packed output scatter | — | 1.382 ms, 1,536 |
| Recurrence-state copy (`f64[256,128]`) | 12.737 ms, 1,536 | 15.109 ms, 1,536 |
| Two coefficient square-root fusions | 1.202 and 0.902 ms | 1.049 and 0.862 ms |

The predicate reduction itself appears as a separate 8.626/9.050 ms event
aggregate. The profile contains 4,999/7,235 `ThunkExecutor::Execute` events
and two wait events for candidate synthesis/transpose; these are nested CPU
trace events, not GPU kernel counts or a reliable standalone launch-overhead
measurement. L4's separate diagnostic counted only 36/768 direct recoveries
for the N=128 B=128 candidate, explaining why fallback work remains visible.
The trace does not isolate a wall-time percentage for recurrence, coefficient
loads or launch overhead.

## Reverse-mode buffers

The [gradient records](gradient64_verified.json) use a real linear loss,
the paired B=128 conditional candidate for coefficient gradients, and the
general arbitrary-angle path for theta gradients. At each executed size,
the JAX coefficient gradient and whole-transform-checkpoint gradient agree
with the separately implemented conjugated transpose. Theta VJP agrees with
a JVP; N=8 and 16 also pass finite differences. This does not replace
full-transform or GPU gradient qualification.

| N | Input autodiff temp | Whole-transform checkpoint temp | Explicit transpose temp | Theta autodiff temp |
|---|---:|---:|---:|---:|
| 8 | 3,522,912 B | 3,522,912 B | 188,232 B | 14,913,424 B |
| 16 | 9,459,168 B | 9,459,168 B | 368,584 B | 41,689,616 B |
| 32 | 33,848,352 B | 33,848,352 B | 792,776 B | 153,644,240 B |
| 64 | 369,046,336 B | 369,046,336 B | 3,021,704 B | 1,701,310,296 B |
| 128, compile only | 1,937,898,240 B | 1,937,898,240 B | 7,479,176 B | 7,723,301,272 B |

These are compiler-reported temporaries, not peak live memory. N=128
gradients were compiled but not executed or verified in that run; the
N=64 executed process's RSS high-water mark was 3,010,674,688 bytes and
includes JAX/compiler allocations. Before N=64, 27,996,209,152 bytes were
available. No N=256 gradient execution was attempted. The fixed B=128 width
pads small sizes and introduces block/tile boundaries, so the table is not a
clean fitted scaling exponent. The N=128 theta-gradient HLO nevertheless
contains history arrays shaped `[2,3,24,16,256,128]`: ring tiles, order
blocks, degree chunks, chunk steps, ring lanes and order lanes. With fixed
tile/block widths, the first three counts grow with N, exposing cubic history
storage in this traversal.

At N=64, 20-sample warm medians/p95s were 25.44/26.22 ms for explicit
transpose, 79.14/80.31 ms for input autodiff, and 78.33/80.04 ms for
whole-transform checkpointing. Host-to-host medians were 25.66, 78.94 and
78.83 ms. Theta autodiff was 409.27/416.75 ms warm and 408.24 ms host-to-host.
In a fresh-process repeat, warm medians were 25.66, 79.24, 79.36 and 403.22 ms
respectively; the [raw repeat](gradient64_repeat.json) includes p95 and
host-to-host samples.
Whole-transform checkpointing did not reduce reported input-gradient buffers;
that result does not rule out finer-grained checkpointing.

## Handoff

For step 04, retain the general `alm_to_modes`/`modes_to_alm` arbitrary-angle
contract and the explicit `healpix_alm_to_modes`/`healpix_modes_to_alm` path.
The latter accepts static `nside`, `lmax`, `mmax`, `tile_size`, optional
`order_block_size`, and `scaling_fast_path`; no separate coefficient plan or
cache is selected. Prefer measured B=128 conditional cases only for the
tested N=128/256 full-order CPU workloads and appropriate directions; use
the original recovery for the N=128 rectangular transpose and the general
path for arbitrary angles. L2 documents severe M=0 regressions for large
blocks, so do not infer a universal dispatch threshold. Peak live memory,
larger gradients, actual worker/compilation counts, tuned CPU and FP64 GPU
remain open.

The next focused gradient follow-up is to evaluate a separately validated
input-adjoint rule using the existing transpose while preserving theta
derivatives and forward-mode support. It must measure memory and timing
independently; this profile does not install such a rule. Separately,
investigate fallback scale recovery only after deriving safe bounds. No
polar skipping or Pallas path is selected. Continue with F1.

The full x64 suite passed 237 tests with the documented near-pole expected
failure.
