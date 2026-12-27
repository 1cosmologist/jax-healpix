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
use the production operators. Example:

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
and GPU behavior remain unmeasured. End-to-end healpy transform impact cannot
be measured until step 04 composes the spherical transform.
