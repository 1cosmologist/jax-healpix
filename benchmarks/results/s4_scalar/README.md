# Step 04 scalar transform evidence

These fresh-process CPU runs use JAX 0.9.0.1, healpy 1.18.1, FP64, seed 1729,
L=M=3N−1 and `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1`. JAX reports one CPU
device; its actual worker count is unknown. Earlier records identify this
machine as an Apple M1 Max. GPU, tuned production threading, true compilation
counts and per-call peak live memory were not measured. The repository's
reference preflight heuristic estimates roughly 0.63 GiB at N=128 before its
optional pixel-sampling allowance; it does not bound actual compiler memory.

All times below are milliseconds. Records contain five synchronized warm
samples at N=128, 20 at N=16, three warmups, p95, lowering, compilation,
transfers, compiler buffers, reference timings and errors. Host-to-host runs
use a compiled callable and omit repeated Python validation. The initial N=16
and N=128 control records validated changed values eagerly before timing;
later runs validate them through a compiled call after measurement. Compiled
lowering and execution were timed separately in both versions.

| N, variant | Direction | Warm JAX | Host-to-host | healpy | Warm JAX / healpy |
|---|---|---:|---:|---:|---:|
| 16 control | synthesis | 1.26 | 1.41 | 0.08 | 15.30 |
| 16 control | analysis | 1.04 | 1.20 | 0.10 | 10.44 |
| 128 control | synthesis | 217.09 | 210.39 | 7.64 | 28.40 |
| 128 control repeat | synthesis | 214.77 | 232.69 | 8.39 | 25.59 |
| 128 blocked | synthesis | 138.53 | 146.37 | 8.65 | 16.02 |
| 128 blocked repeat | synthesis | 150.14 | 147.95 | 8.58 | 17.49 |
| 128 public | synthesis | 158.33 | 158.46 | 8.41 | 18.82 |
| 128 control | analysis | 145.00 | 144.42 | 11.05 | 13.12 |
| 128 control repeat | analysis | 152.22 | 152.14 | 11.73 | 12.98 |
| 128 blocked | analysis | 142.35 | 133.08 | 11.43 | 12.45 |
| 128 blocked repeat | analysis | 130.83 | 129.68 | 11.55 | 11.33 |
| 128 public | analysis | 150.56 | 150.93 | 11.40 | 13.21 |

The blocked synthesis benefit repeated, so the public single-map CPU path
uses it for exactly N=128, L=M=383. The analysis gain was inconsistent;
analysis and all other workloads retain the control. Larger and truncated
workloads remain for Q1. The public N=128 synthesis lowering/compilation times
were 2.55/3.29 seconds; analysis took 0.97/1.80 seconds. Compiler temporary
buffers were 11.33 MB and 11.41 MB, respectively, excluding arguments,
outputs and unmeasured runtime overhead. Latitude, longitude and gather
costs were not separately profiled in the composed program; earlier
[stage experiments](../p0_baseline/README.md) are not additive measurements.

The [phase-table run](n128_phase.json) used 0.79 MB and took 346 ms to set up.
Warm synthesis/analysis medians were 220.51/152.20 ms on the rectangular
path, with no observed saving relative to the control; no break-even count
can be inferred and no automatic cache was selected.

All N=128 cases passed the global budgets. The public synthesis and analysis
relative L2 errors were 2.66e−14 and 2.65e−14. Maximum absolute errors were
2.06e−10 and 1.22e−15 against reference peaks of 697.58 and 0.0279. These
measurements do not establish speed or memory parity with healpy.

## Small-resolution grid

`tools/validate_scalar_grid.py` checked both compiled directions against
healpy with the small-case elementwise budget for NSIDE 1, 2, 4, 5, 8 and 16.
It covered every distinct combination of L in `{0, 1, 2*N, 3*N-1}` and M in
`{0, floor(L/2), L}`: 51 combinations in total. The worst absolute errors were
5.62e−13 for synthesis and 1.74e−15 for analysis. The largest relative L2
errors were 1.08e−14 and 5.84e−15. These are accuracy checks, not timings.
NSIDE 3 is excluded as requested. Raw results:
[N=1](grid_n1.json), [N=2](grid_n2.json), [N=4](grid_n4.json),
[N=5](grid_n5.json), [N=8](grid_n8.json), [N=16](grid_n16.json).
The [scalar contract](../../../docs/scalar.md) gives the command and
environment requirements.

Raw records: [N=16](n16_control.json), [N=128 control](n128_control.json),
[control repeat](n128_control_repeat.json), [blocked](n128_blocked.json),
[blocked repeat](n128_blocked_repeat.json), [phase](n128_phase.json),
[public](n128_public.json). Commands and variants are in the
[benchmark instructions](../../README.md#composed-scalar-transforms).
