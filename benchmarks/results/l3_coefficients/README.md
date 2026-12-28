# L3 recurrence-coefficient experiment

The baseline is the L2 implementation. The candidate prepares packed FP64
tables for A(l,m) and 1/A(l−1,m), with finite dummy entries at the diagonal
and first off-diagonal. It preserves the grouping of the recurrence and
changes division by the previous factor to multiplication by its reciprocal.
Tables are prepared either within each compiled call (`per-call`) or once as
explicit device-array arguments (`plan`); theta is never cached. No cache is
used. The [candidate source archive](candidate_sources.tar.gz) overlays the
[L2 snapshot](../l2_blocks/README.md) in a clean P0 checkout; its SHA-256 is
`a841c324f56a50f36139641ca4c0828bd554fd3c7ef56eb5d8901289f559445f`.

The experiment used the P0 machine, FP64, seed 1729, one-thread environment
and DUCC setting, project angles, paired geometry and tile size 256. N=32
used 20 samples; N=128 and N=256 used five. Every configuration was checked
against DUCC. Each JSON record includes warm and host-to-host distributions,
transfers, setup, lowering, compilation, errors and compiler temporary bytes.
For example:

```sh
export JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
PYTHON=/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python
"$PYTHON" benchmarks/latitude.py --nside 128 --tile-size 256 --threads 1 --samples 5 --theta-source project --path paired --coefficients on-demand --output /private/tmp/on-demand.json
"$PYTHON" benchmarks/latitude.py --nside 128 --tile-size 256 --threads 1 --samples 5 --theta-source project --path paired --coefficients per-call --output /private/tmp/per-call.json
"$PYTHON" benchmarks/latitude.py --nside 128 --tile-size 256 --threads 1 --samples 5 --theta-source project --path paired --coefficients plan --output /private/tmp/plan.json
"$PYTHON" -m pytest -q -p no:cacheprovider tests/test_latitude_coefficients.py
```

N=32 includes M=0, 47 and 95 with both rectangular and B=16 traversal.
N=128 and 256 use full order, both rectangular and B=128 traversal. Times
below are warm medians in seconds, synthesis / transpose.

| N, traversal | On demand | Per call | Reused plan |
|---|---:|---:|---:|
| 128, rectangular | 0.22988 / 0.15064 | 0.24679 / 0.15524 | 0.22260 / 0.15406 |
| 128, B=128 | 0.17654 / 0.14972 | 0.17977 / 0.15847 | 0.17973 / 0.15835 |
| 256, rectangular | 1.54792 / 1.18200 | — | 1.56363 / 1.12506 |
| 256, rectangular repeat | 1.41582 / 1.08175 | — | 1.44196 / 1.11887 |
| 256, B=128 | 1.11362 / 1.04573 | — | 1.20701 / 1.08548 |
| 256, B=128 repeat | 1.13689 / 1.02522 | — | 1.25509 / 1.12421 |

The first rectangular N=256 transpose showed a 56.94 ms apparent saving;
the fresh-process repeat instead regressed by 37.12 ms. The initial result
would imply about 13 uses to recover the measured 0.728 s first plan setup,
but that crossover is not established by the repeat. Other N=128 differences
were small or favored on-demand calculation. At N=32 the plan showed no
consistent benefit across order ranges and traversals. The N=256 B=128 plan
regressed in both directions in both runs. Candidate/reference DUCC ratios
and p95 values are in the records; the repeated N=256 B=128 plan ratios were
29.9/33.7 versus 27.4/31.0 for on-demand.

Two tables use 1,182,720 bytes at L=M=383 and 4,724,736 bytes at L=M=767.
For the plan, first eager setup (including initial JAX primitive compilations)
was 0.714 s at N=128 and 0.708–0.728 s at N=256; a subsequent build was
2.85–3.55 ms and 11.44–13.66 ms, respectively. The plan is created directly
on device, so host-to-device timing does not include a separately materialized
host plan. At N=128 B=128, compiler temporaries were 6,694,212/7,231,104
bytes with the plan versus 6,696,196/7,233,160 on-demand, plus the plan's
resident arrays. Per-call preparation increased the temporary reports to
7,876,932/8,413,824 bytes. None of these are peak live-memory measurements.
Before N=256 the machine reported 30,019,764,224 available bytes.

The [IR archive](hlo_text.tar.gz) captures separate N=32 processes. In the
optimized plan degree loop the two recurrence-factor square roots are
replaced with gathers; square roots remain for diagonal/first-off-diagonal
work. The per-call IR computes the packed tables outside the degree loop in
that fixture rather than embedding full table constants. Larger cases and
other backends were not inspected. The plan tests covered direct factors at
boundaries and random interior indices, changed inputs, both traversals and
directions, adjoints, input and theta gradients, and the L=2700 polar recovery
fixture. Eleven focused tests passed. GPU, peak live memory, real worker
counts and backend compilation counts were not measured. The candidate's
full x64 suite passed 225 tests before it was removed.

Decision: reject the extra plan path and retain on-demand coefficients;
the extra tables did not yield a repeatable relevant gain. The candidate and
raw records remain available for future evaluation. Next: L4.
