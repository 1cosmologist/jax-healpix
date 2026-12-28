# Scalar CPU comparison with ten threads available

These measurements repeat the step 04 scalar workloads at NSIDE 16 and 128,
L=M=3N−1, FP64/complex128, seed 1729, with 20 synchronized samples after
three warmups. They use CPU, `OMP_NUM_THREADS=10`, `DUCC0_NUM_THREADS=10`,
`OPENBLAS_NUM_THREADS=1`, and a verified DUCC pool size of ten. OpenBLAS was
limited independently; it is not the transform thread pool. The machine
reported ten logical CPUs and one JAX CPU device. A single JAX device does
not imply a single CPU core. No GPU was involved.

The table uses the same input arrays for all three libraries and reports warm
median milliseconds. JAX calls are compiled with resident input and synchronized;
healpy and DUCC calls use host-resident arrays. `OMP_WAIT_POLICY=PASSIVE` was
set for this comparison. Each candidate was checked against healpy's output
using the existing global accuracy budget before timing. Analysis is uniform,
with `iter=0` and pixel area applied once.

| NSIDE | Direction | JAX ms | healpy ms | DUCC ms | JAX / healpy |
|---|---|---:|---:|---:|---:|
| 16 | synthesis | 1.430 | 0.291 | 0.148 | 4.9 |
| 16 | analysis | 1.087 | 0.278 | 0.144 | 3.9 |
| 128 | synthesis | 139.351 | 1.631 | 1.551 | 85.4 |
| 128 | analysis | 151.493 | 2.446 | 1.418 | 61.9 |

Ten threads were available, but average process CPU use was below ten cores.
The figures below divide total process CPU seconds by elapsed wall seconds
over the timed calls. They include process overhead and do not measure peak
concurrency, individual cores, or the size of JAX's worker pool.

| NSIDE | Direction | JAX cores | healpy cores | DUCC cores |
|---|---|---:|---:|---:|
| 16 | synthesis | 2.01 | 2.52 | 3.26 |
| 16 | analysis | 1.14 | 2.56 | 3.27 |
| 128 | synthesis | 3.54 | 5.84 | 7.66 |
| 128 | analysis | 3.25 | 5.59 | 6.38 |

An additional fresh-process JAX check with
`XLA_FLAGS='--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=10'`
averaged 3.36 and 3.19 cores and took 149.4 and 157.6 ms for synthesis and
analysis. The effectiveness of that intra-op setting was not independently
established; this observation does not prove that JAX ran all ten cores.

A separate fresh-process public-API repeat with passive OpenMP waits measured
JAX warm medians of 148.5 and 148.1 ms, compared with healpy's 1.54 and
2.34 ms. Its compiled JAX host-to-host medians were 150.2 and 147.3 ms;
lowering and compilation took 2.38 + 3.01 seconds for synthesis and
0.88 + 1.66 seconds for analysis. Host-to-host timings omit repeated Python
validation. The comparison and repeat varied; they should not be treated as
precise estimates of a performance change. Peak live memory and GPU behavior
were not measured.

The same-input comparisons were collected by an inline diagnostic using
`benchmarks/scalar.py`'s seeded input generation and DUCC's HEALPix RING
geometry. The diagnostic itself is not retained as a standalone script.
Raw timings, errors, settings and process CPU totals are in
[N=16](n16_comparison.json), [N=128](n128_comparison.json), and the
[explicit-XLA check](n128_jax_xla10.json). The existing runner records its
public JAX/healpy calls and compilation separately:
[N=16](n16_public.json), [N=128](n128_public.json), and
[N=128 repeat](n128_public_repeat.json). The first two runner records used
the default OpenMP wait policy; the repeat used `PASSIVE`.

To rerun the existing public benchmark with ten OpenMP threads, set the
environment as above and run `benchmarks/scalar.py --nside 128 --variant
public --samples 20 --output PATH` with the project's conda Python. The
existing runner does not include DUCC or measure process CPU utilization.
