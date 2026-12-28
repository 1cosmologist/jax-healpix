# Reference benchmarks

`reference.py` verifies each result before timing it. It compares healpy with
DUCC for scalar and polarized synthesis and uniform analysis (iterations 0 and
3), and RING `ang2pix`. It checks `alm2cl` against an independent packed-mode
sum. Inputs are seeded, host-resident FP64/complex128, with L=M=3N−1; map
analysis uses uniform weights. Timing is synchronous wall time. This runner measures reference implementations only; the separate layout runner
below compares JAX geometry and coefficient indexing with healpy.

For example, using the prescribed environment:

```sh
MPLCONFIGDIR=/private/tmp/mpl-jax-healpix XDG_CACHE_HOME=/private/tmp \
JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python benchmarks/reference.py \
  --nside 256 --threads 1 --samples 20 --output benchmarks/results/cpu_n256_threads1.json
```

Run each configuration in a fresh process, without competing benchmark runs.
Use `--case alm2map_scalar` (repeat the option for more cases) to rerun a
subset; the selected cases are recorded in the output.
Use `--accuracy-only` to collect one verified comparison per library without
warmups or repeated timing samples.
`OMP_NUM_THREADS` must match `--threads`; DUCC receives that thread count
explicitly. The runner uses three warmups by default and retains every timing,
median, p95, throughput, first call, geometry/setup time, versions, thread
environment, backend, device and a heuristic memory preflight estimate. The
estimate is not a guarantee against running out of memory.
It checks large numerical outputs against the validation contract's relative
L2 and peak-scaled maximum-error budgets and records the worst index; pixel
indices must match exactly. Polarized comparisons also report errors by
component and maximum errors by ring, degree and order. Ring colatitudes are
recorded in the metadata. The independent `alm2cl` check also uses the
small-case elementwise budget.
The reported RSS is the process high-water mark, not isolated peak live memory
for an individual call. Native plan creation is not separable from first-call
timing except for the separately reported DUCC geometry setup. Use at least 20
samples, or five for expensive cases, as specified by the validation contract.
The output is checkpointed after each record; `complete: false` indicates an
unfinished run. Earlier NSIDE 256 records predate checkpointing and the
relative-L2 and worst-index fields; their absolute errors were checked with a
stricter elementwise tolerance. Older records also predate component-level
error reporting. The recorded runner hashes identify the then-current script;
those earlier script revisions were not saved separately. The workload
definitions are unchanged, but current runs include additional diagnostics.

`results/` contains reference observations rather than performance parity
claims. The recorded machine and threading are not yet a qualified production
configuration. Compare repeat runs before drawing conclusions about close
results. `jax_timing.measure_jax` is a reusable fixed-shape candidate helper:
it validates results and separately measures transfer, lowering, compilation,
synchronized execution and host-to-host calls. Its memory statistics depend on
the backend, and its actual compilation count is not yet instrumented. The
layout runner uses it; workload-specific plan and cache measurements remain
pending.

The stored runs include NSIDE 256 with one and four threads and NSIDE 512 and
1024 with four threads. Files ending in `_accuracy.json` contain independent
single-call comparisons with ring/degree/order error breakdowns; they are not
timing samples. The NSIDE 256 one-thread scalar synthesis repeat is stored
separately. The NSIDE 1024 runs used `--max-memory-gib 12`.

## Geometry and packed-alm indexing

`pixels.py` verifies and benchmarks the six RING angle, pixel and vector
conversions against healpy. Use the same environment as `layout.py`, with
`--nside 256 --count 1000000 --samples 20 --output <path>`. Run scalar
(`--count 1`) and batch cases in separate fresh processes. Results include
compiled and public host-to-host timings, lowering, compilation, transfer and
raw samples. See [step 08a results](results/pixels_08a/README.md).

`pixel_geometry.py` compares face coordinates, ordering, boundaries,
neighbors, interpolation and maximum pixel radius using the same environment.
See [step 08b/c results](results/pixels_08bc/README.md) for scalar and
100,000-element runs; reorder uses a full NSIDE 256 map in each run.

`layout.py` checks and times vectorized `Alm.getidx`, `Alm.getlm`, and
`ringinfo` against healpy. Example (run from the project root):

```sh
MPLCONFIGDIR=/private/tmp/mpl-jax-healpix XDG_CACHE_HOME=/private/tmp \
JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python benchmarks/layout.py \
  --nside 256 --samples 20 --output benchmarks/results/layout_n256_threads1.json
```

Raw reference, eager candidate, compiled device and host-to-host timings are
retained with median and p95. The compiled host-to-host path calls the already
compiled executable and includes transfers, but omits eager Python validation.
The eager path includes validation and synchronization. Compilation count,
per-call peak live memory, actual JAX worker count, GPU and tuned production
thread evidence are unavailable. CPU device memory statistics may be null.
The one- and four-thread environment settings do not establish JAX's actual
worker count and are not a qualified production benchmark. Use `--case ringinfo`
to measure only that operation. The runner initializes the JAX backend first,
then records `first_public_call_seconds` (including any kernel compilation)
and checks the public result. `candidate_eager` synchronizes the public call
with host input and device output; `public_host_to_host` also obtains host
results and includes eager validation. `host_to_host` instead uses an already
compiled executable and explicit transfers, bypassing public validation.

The `layout_n*_threads*.json` files retain the original step 01 measurements.
The `ringinfo_jit_n*_threads*.json` files contain measurements after compiling
the ring kernels. A second NSIDE 256 one-thread run records repeat variability.
These records include raw samples; their reported thread settings do not
establish JAX's actual worker count.

## Longitude stages

`longitude.py` independently checks and times JAX map-to-mode and
mode-to-map operations against DUCC `map2leg` and `leg2map`. It measures all
equatorial rings, both polar caps, and a full map separately. Regional wrappers
use the same equal-length FFT kernels and scatter layout as the implementation,
but accept compact inputs and omit full-map assembly. The full-map measurements
use the full operators with the selected FFT method. Example:

```sh
JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python benchmarks/longitude.py \
  --nside 16 --threads 1 --samples 20 --output benchmarks/results/longitude_n16_threads1.json
```

The records include 20 synchronized samples, separate compile and transfer
timings, DUCC host timings and candidate/reference ratios. The existing NSIDE
4, 8 and 16 records are small FP64 cases with one-thread environment settings;
they are useful for observing compilation growth, not for a production parity
claim. JAX's actual worker count, compilation count, per-call peak live memory
and GPU behavior remain unmeasured. Separate [composed transform measurements](results/s4_scalar/README.md)
compare both public directions with healpy.

For the F1 comparison, use `--fft-method complex` for the original control or
`--fft-method real` for the half-spectrum candidate, in separate fresh
processes with the same NSIDE and sample count. The records include global,
per-ring and (for analysis) per-order errors, theoretical complex spectrum
bytes and compiler-reported buffer sizes. Spectrum bytes describe the summed
ring spectra for a single map; compiler buffers are not peak live memory.
Use `--region` and `--direction` to repeat a subset on the same seeded inputs;
use `--mmax` to measure a truncated order range.
`longitude_f1_gradients.py` additionally compares batched execution and input
gradient buffers with the complex-FFT control.

`longitude_plan.py` compares on-demand geometry with the explicit F2 phase
table. Run `--variant control` and `--variant plan` in separate fresh
processes. It records first setup, table transfer and resident bytes as well
as stage timings against DUCC; `--mmax` selects truncated orders. The
`longitude_plan_gradients.py` diagnostic compares batched values and input
gradient buffers with and without the dynamic table.

`bluestein.py` checks and times a single shifted ring against DUCC and the
exact FFT. Use `--padding 1` or `--padding 2` for two convolution lengths.
`bluestein_accuracy.py` reports strict elementwise failures as well as the
large-output error metrics when diagnosing a ring that fails the timed runner.

## Latitude stages

`latitude.py` compares both unweighted scalar Legendre directions against
DUCC `alm2leg` and `leg2alm` on all HEALPix rings, using seeded complex128
inputs with L=M=3N−1. For example:

```sh
JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python benchmarks/latitude.py \
  --nside 256 --threads 1 --samples 5 --output benchmarks/results/latitude_vectorized_n256_threads1.json
```

Normal runs check outputs and retain synchronized raw samples, compilation,
transfers and ratios. Use at least 20 samples, or five for expensive cases.
For a comparison on identical project HEALPix angles, pass
`--theta-source project --path general` and repeat with `--path paired`.
The paired path derives its geometry internally; the general path accepts
theta as an argument. Defaults retain the original DUCC-angle general path.
`latitude_pairing_cost.py` times a single northern tile with one accumulator
and with parity accumulators plus full-ring reconstruction. The timing
difference combines both costs and is not an exclusive profile attribution.
Use `--mmax` to benchmark a truncated order range and `--order-block-size`
to select the experimental blocked latitude traversal; omit the latter for
the rectangular control.
Use `--scaling-fast-path` to measure conditional scale recovery. The separate
`latitude_scaling_frequency.py` diagnostic counts branch decisions using
instrumentation; do not use its execution time as a benchmark.
`latitude_profile.py` records a separate warm CPU trace and optimized HLO for
the paired rectangular control and the blocked conditional-scaling candidate;
`summarize_latitude_profile.py` reports overlapping event durations without
treating them as wall-time shares. `latitude_gradient_memory.py` compares
input autodiff, whole-transform checkpointing and the explicit transpose, and
also checks angle gradients. Its compiler buffers and process RSS high-water
mark are not per-call peak live memory. Use `--compile-only` for larger
shapes when execution would exceed the available memory budget.
`--accuracy-only` performs one compiled call in each direction and records a
single first execution and reference timing; these single calls are not a
benchmark. Current runs checkpoint after each completed direction and set
`complete` only after both pass. Records include global errors and, in runs
produced by the current runner, maximum errors by ring and order for synthesis
and by degree and order for the transpose. The runner records compiler-reported argument, output,
temporary and generated-code sizes when available; these are not a measurement
of peak live memory. JAX worker counts, true compilation counts, peak live
memory, production threading and GPU behavior remain unmeasured. These stage
comparisons cannot establish end-to-end healpy transform performance.
The `latitude_n*` records predate the vectorized recurrence; the newer
`latitude_vectorized_n*` records use the current implementation and default
256-ring tile. The older timing records use 32-ring tiles, so those comparisons
include the effects of tiling and the rescaling change as well as vectorization.

## Composed scalar transforms

`scalar.py` measures full scalar synthesis and uniform `iter=0` analysis
against healpy on identical seeded data. It checks both directions before
timing, reports global errors, synchronizes calls and retains raw samples,
compilation, transfers and compiler buffer sizes. For example, run each
variant in a fresh process with the prescribed environment:

```sh
MPLCONFIGDIR=/private/tmp/mpl-jax-healpix XDG_CACHE_HOME=/private/tmp \
JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python benchmarks/scalar.py \
  --nside 128 --variant public --samples 5 --output /private/tmp/scalar128.json
```

`control` selects paired rectangular latitude, `blocked` adds 128-order
blocks and conditional scale recovery, and `phase` supplies a reusable phase
table to the rectangular control. `public` measures the public dispatch.
The host-to-host measurements use a compiled callable and include transfers;
they do not include repeated eager Python validation. They do not measure
peak live memory or actual JAX worker counts. See the
[step 04 records](results/s4_scalar/README.md) for decisions and limitations.
