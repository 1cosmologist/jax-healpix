# F2: reusable longitude phases

The control uses F1's real analysis and complex synthesis with phases computed
inside each call. The candidate prepares a complex device array with one row
per polar pair and two equatorial rows, and passes that array as a dynamic JAX
argument. Both methods and directions can use the table; synthesis conjugates
it. The optional `_make_phase_table` and `_phase_table` interface is retained
for explicit reuse. There is no automatic cache or dispatch. Shape and dtype
checks prevent accidental reuse with incompatible geometry or precision.

The [optimized CPU HLO](optimized_hlo.tar.gz) for full N=16 control analysis
and synthesis contains 16 sine and 16 cosine operations in each direction.
The corresponding plan-call programs contain none; their entry parameters
include the phase array. Phase creation itself still computes the phases.
Operation counts do not establish a wall-time breakdown.

The [source snapshot](sources.tar.gz) records the candidate and runners;
its SHA-256 is `60a25c8ae113456b59ca9e8f5a8da18685539987e255611ee49b5e8491194360`.
The optimized HLO archive has SHA-256
`5f01b8ed569d641dfa23fb9728b67cf68c48041c07a2fc5d698b58419b75a462`.

Runs used conda Python 3.12.10, JAX 0.9.0.1, DUCC 0.37.1, NumPy 2.2.5,
Apple M1 Max CPU, x64, seed 1729, M=3N-1 and OMP/OPENBLAS/DUCC thread
settings of one. Actual JAX worker count is unknown. Control and plan ran in
separate fresh processes. Each timed result is checked against DUCC; records
contain three warmups, 20 synchronized samples, p95, compilation, transfers,
compiler buffers and per-ring/per-order errors. These are longitude-stage
measurements, not end-to-end healpy comparisons.

```sh
export JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
PYTHON=/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python
"$PYTHON" -m pytest -q -p no:cacheprovider tests/test_longitude.py tests/test_longitude_plan.py
"$PYTHON" -m pytest -q -p no:cacheprovider
"$PYTHON" benchmarks/longitude_plan.py --nside 256 --threads 1 --samples 20 --variant control --output /private/tmp/f2-control.json
"$PYTHON" benchmarks/longitude_plan.py --nside 256 --threads 1 --samples 20 --variant plan --output /private/tmp/f2-plan.json
"$PYTHON" benchmarks/longitude_plan_gradients.py --nside 16 --batch 4 --samples 20 --output /private/tmp/f2-gradients.json
```

Repeat the two stage commands with N=16 and 512 for the other main workloads;
add `--mmax 0` for the truncated-order records. Files ending in `_repeat`
contain independent process repeats. The [raw records](.) retain all samples.

## CPU results

Warm full-map medians are in milliseconds; DUCC is from the plan runs.

| N | Direction | Control | Plan | Plan / control | DUCC | Plan / DUCC |
|---|---|---:|---:|---:|---:|---:|
| 16 | analysis | 0.135 | 0.081 | 0.603 | 0.049 | 1.66 |
| 16 | synthesis | 0.139 | 0.111 | 0.799 | 0.049 | 2.27 |
| 256 | analysis | 4.203 | 3.394 | 0.807 | 7.086 | 0.48 |
| 256 | synthesis | 9.016 | 7.884 | 0.874 | 7.690 | 1.03 |
| 512 | analysis | 19.787 | 14.410 | 0.728 | 31.904 | 0.45 |
| 512 | synthesis | 35.550 | 30.418 | 0.856 | 31.539 | 0.96 |

The plan/control ratios in fresh repeats were 0.861/0.922 at N=256 and
0.733/0.856 at N=512 (analysis/synthesis). With N=256 and M=0, the first
ratios were 0.986/0.893; no repeated low-order benefit is claimed.

First table construction took 0.267, 0.316 and 0.275 s at N=16, 256 and 512,
including JAX's eager compilation of the preparation operations. Resident
table sizes were 13,056, 3,158,016 and 12,607,488 bytes. Dividing that
first setup time by the initial per-call warm savings gives approximately
4,975/9,550, 391/279 and 52/54 calls (analysis/synthesis), respectively.
This setup-only calculation excludes transfer, lowering, compilation,
first-call and host-to-host differences; those are retained separately in the
records. At N=512 control/plan compilation was 6.680/4.546 s for analysis
and 13.370/12.936 s for synthesis. Host-to-host measurements in the runner
transfer the table for each call; warm measurements reuse a device-resident
table. CPU transfers can use shared memory and do not establish GPU costs.

At N=512, compiler-reported control/plan temporary bytes were about
52.01/51.62 MB for analysis and 156.55/156.50 MB for synthesis. The table is
an additional input. These are not peak live-memory measurements. The N=16
batch-4 diagnostic reported analysis-gradient temporaries of
1,503,632/1,479,360 bytes and synthesis-gradient temporaries of
1,024,513/999,616 bytes (control/plan), after checking the results against
the control. It does not qualify larger gradient or GPU memory behavior.

The plan tests check both FFT methods, directions, changed inputs, batches,
N=1, 2 and 5, zero/partial/aliased orders, FP32 and FP64, DUCC, JVP/VJP,
packed-real adjoints, dynamic argument reuse, and incompatible shape/dtype
rejection. At N=512 the plan's relative L2 errors against DUCC were
3.43e-16/3.92e-16 and peak-scaled maximum errors were 3.13e-15/1.70e-14
(analysis/synthesis). No tolerance was relaxed. GPU, true compilation
counts, per-call peak live memory and composed healpy performance remain open.
The combined longitude suite passed 123 tests, and the full suite passed 320
tests with the existing L5 near-pole expected failure.
