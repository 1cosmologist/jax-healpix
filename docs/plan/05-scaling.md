# 05 · Optimize the scalar transform one change at a time

**Next** — Run [E1–E3](05d-cpu.md) in priority order before expanding Q1.
[Step 04](04-scalar.md) established the composed scalar baseline.
The [round one review](05c-optimization-review.md) covers the earlier
P0 through F4 experiments. The stage costs below describe that earlier baseline.

## What costs time

At NSIDE 512 and L = M = 1535, latitude accounts for over 99% of the sum
of the two warm JAX stage medians in either direction. Start there. Longitude
has a separate cold-start problem. These are independent stage timings on
CPU, with DUCC using one thread. The JAX worker count is unknown.

| FP64 stage | JAX warm median | DUCC warm median | JAX / DUCC | JAX lowering + compilation |
|---|---:|---:|---:|---:|
| Latitude synthesis, alm2leg | 13.325 s | 225.64 ms | 59.06 | 70.31 + 97.63 ms |
| Latitude transpose, leg2alm | 13.454 s | 179.11 ms | 75.12 | 37.53 + 95.32 ms |
| Longitude analysis, map2leg | 30.92 ms | 32.55 ms | 0.95 | 2.85 + 6.08 s |
| Longitude synthesis, leg2map | 35.65 ms | 31.64 ms | 1.13 | 5.36 + 13.63 s |

Sources are the [vectorized latitude run](../../benchmarks/results/latitude_vectorized_n512_threads1.json)
with five samples and [longitude repeat](../../benchmarks/results/longitude_n512_threads1_repeat.json)
with 20. The [first longitude run](../../benchmarks/results/longitude_n512_threads1.json)
gave ratios 0.93 and 1.17. Regional wrappers have different assembly costs.
Do not add their times to estimate a full call.

- **Latitude** already uses compiled JAX loops. Each degree sweeps a tile of
  256 rings by all orders, including orders above that degree. Both hemispheres
  repeat the recurrence. The CPU optimized HLO at N=128 retained a power
  operation inside the degree loop for general exponent recovery. Repeated
  coefficient calculations, state traffic and packed output updates are other
  candidates for profiling. Their individual time shares are unknown.
  A five-sample N=128 diagnostic changing only 256 rings to 32 increased
  synthesis from 234 to 440 ms and transpose from 232 to 512 ms. Reproduce
  before relying on this local observation. See also the earlier
  [loop comparison](../../benchmarks/results/latitude_vectorization_ab_threads1.json).
- **Longitude** traces one Python group per distinct ring length. At N=512
  this produces 511 polar pairs plus one batched equatorial block. The loop
  expands the compiled program. Warm execution runs compiled FFTs. Reducing
  compilation must be weighed against the extra FFTs of a convolution method.

## How to take a task

1. Read [AGENTS.md](../../AGENTS.md), [validation](validation.md) and the
   first open [queue item](tracker.md#optimization-queue). Describe that
   change and obtain approval before writing code. Preserve local work.
2. Start with E1. Record each decision before proceeding to E2 and E3.
   Keep the [latitude](05a-latitude.md) and [longitude](05b-longitude.md)
   experiments as controls and retain their numerical prerequisites.
   L6 depends on a passing L5 and F4 on a passing F3. If either prerequisite
   fails, record the failure, retain the verified path and skip its dependent
   experiment. Keep other work moving.
3. Compare each change against both the last accepted variant and DUCC on
   identical inputs. Keep the initial methods available as test references.
   Document new code and change only the assigned algorithm or measurement.
   Keep experimental dispatch internal. Never call a reference library from
   a compiled kernel.
4. Apply the checks below. Update the tracker with task ID, changed files,
   commands, baseline and candidate identifiers, raw record links, error
   changes, time ratios, memory, decision, remaining risks and next task.
   Update the [ledger](../compatibility.md) for observable differences.

## P0 Reproduce the baseline

Use the checkout being optimized, including current local files. Record HEAD
and the working tree differences so a later agent can reconstruct the baseline.
From the repository root run the relevant commands in a fresh shell. Use a
new output directory for each variant and retain the records with the handoff.

```sh
PYTHON=/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python
export JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
OUT=$(mktemp -d /private/tmp/jax-healpix.XXXXXX)
echo "$OUT"
"$PYTHON" -m pytest -q tests/test_latitude.py tests/test_longitude.py
"$PYTHON" benchmarks/latitude.py --nside 128 --tile-size 256 --threads 1 --samples 5 --output "$OUT/latitude128.json"
"$PYTHON" benchmarks/longitude.py --nside 16 --threads 1 --samples 20 --output "$OUT/longitude16.json"
```

1. Confirm seed 1729, x64, versions, backend, hardware and thread settings.
   Use N=128 latitude and N=16 longitude for quick diagnostics. Repeat the
   relevant stage at N=256 and 512 before selecting a default. Change output
   names with each size. Preflight memory before larger runs.
2. Inspect the lowered and optimized program separately from timing runs.
   For CPU, set `XLA_FLAGS=--xla_dump_to=$OUT/hlo` before starting a fresh
   benchmark process. Locate the degree loop, exponent recovery, gathers,
   scatters, copies and distinct FFT shapes. Record program size and use
   a device profile for time attribution. IR operation counts alone cannot
   measure elapsed time. Record unavailable instrumentation explicitly.
3. Check that the benchmark calls the intended variant. The latitude script
   currently passes arbitrary theta arrays and longitude regional wrappers
   rebuild their own groups. When introducing specialized paths, add an
   explicit comparison through those paths and keep the general controls.
   Time plan construction and transfers separately. Verify repeated calls
   on changed inputs with the same shapes reuse the executable.
4. Exit with reproducible controls for both directions and a record of known
   gaps. Never overwrite the original benchmark records.

## Checks for every experiment

- Run the affected test module, then the full x64 suite with
  `"$PYTHON" -m pytest -q`. Follow [validation](validation.md) for the size
  matrix, batches, precision, reference conventions and derivatives. Exclude
  NSIDE 3. Test eager, JIT, incomplete tiles and repeated calls. Keep weights
  outside both stages. Test unchanged inputs and no host callbacks.
- Compare each direction independently. Keep existing stricter tests. Small
  FP64 starts at absolute 1e−12 plus relative 1e−11, adjoint residual ≤1e−11.
  Large nonzero outputs require relative L2 ≤1e−10 and maximum absolute error
  ≤1e−9 times the reference peak. Check zeros by absolute leakage, finiteness,
  worst indices and error by ring, degree or order. Investigate deterioration
  even within budget. N=512 latitude relative L2 was 9.44e−13 and 8.07e−13.
  Never relax tolerances to accept a candidate.
- Synchronize outputs, warm up three times, collect 20 samples or five for
  expensive cases. Report median, p95, lowering, compilation, first execution,
  resident and host-to-host times. Repeat close calls in fresh processes.
  Investigate regressions above 5%. Report plan bytes, compiler temporaries
  and measured peak live bytes separately, including gradients and batching.
- Keep a candidate when accuracy holds and the targeted benefit repeats.
  Report tradeoffs by direction and size. If a change loses or is within
  noise, keep the simpler verified path and record the result. Never multiply
  arithmetic savings together to predict wall-clock speedup.

## Q1 Qualify the composed transform

1. After 04, compare scalar synthesis with healpy alm2map and uniform analysis
   with map2alm(iter=0), with matching band limits, no smoothing or extra
   weights. Apply pixel area once in analysis. Compare against DUCC stages
   and full operators separately. Include random, masked and single-mode cases.
2. Follow the full [qualification matrix](validation.md) on one-thread and
   tuned CPUs and an FP64 GPU. Include N=256, 512, 1024 and larger cases after
   memory preflight. Record skips, actual worker counts where available,
   executable counts, kernel launches, transfer costs and plan reuse.
3. Check O(N²) storage at L proportional to N, including caches and gradients
   for fixed batch size, and O(N³) or better arithmetic. If autodiff retains
   degree history, measure checkpointing or a separately verified linear
   transpose. Preserve angle derivatives. Check complex cotangent conventions.
4. Report each workload separately. Require repeated median candidate/reference
   ≤1 for each claimed comparison, with accuracy and memory gates satisfied.
   Report CPU and GPU results separately. Leave missing evidence open. For
   any remaining slowdown name the largest measured cost and the next
   single experiment. Stage timing alone cannot establish healpy parity.
