# L4 conditional scale recovery

The baseline is the L2 rectangular or blocked recurrence with general
`ldexp` recovery at every degree. The candidate uses a scalar compiled
conditional: when every active exponent in a tile/block is zero, it contracts
the stored state directly; otherwise it uses the original `ldexp` path. The
rescaling thresholds and recurrence itself are unchanged. No multi-degree
rescaling bypass or polar skipping was attempted. The original path remains
the default; `scaling_fast_path=True` explicitly selects the candidate.

The [candidate source archive](candidate_sources.tar.gz) overlays the
[L2 snapshot](../l2_blocks/README.md) in a clean P0 checkout. Its SHA-256 is
`dd0f17adbf9886b41a89e5da6bb638807d6135d8107943485a84d890bd09535f`.
Runs used the P0 machine and environment, FP64, seed 1729, paired geometry,
project angles, tile size 256, L=3N−1 and one DUCC thread. N=32 cases used
20 samples; N=128 and 256 full-order cases used five. The N=128 M=0 repeat
used 20 samples. Each candidate and control ran in a separate process and
was checked against DUCC. The JSON records retain p95, warm and host-to-host
samples, transfers, lowering, compilation, error breakdowns and temporaries.

```sh
export JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
PYTHON=/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python
"$PYTHON" benchmarks/latitude.py --nside 128 --tile-size 256 --threads 1 --samples 5 --theta-source project --path paired --order-block-size 128 --output /private/tmp/scaled.json
"$PYTHON" benchmarks/latitude.py --nside 128 --tile-size 256 --threads 1 --samples 5 --theta-source project --path paired --order-block-size 128 --scaling-fast-path --output /private/tmp/conditional.json
"$PYTHON" benchmarks/latitude_scaling_frequency.py --nside 128 --order-block-size 128 --output /private/tmp/frequency.json
"$PYTHON" -m pytest -q -p no:cacheprovider tests/test_latitude_scaling.py
"$PYTHON" -m pytest -q -p no:cacheprovider
```

Warm medians below are seconds, synthesis / transpose; B=0 is rectangular.

| N, M, B | Original | Conditional |
|---|---:|---:|
| 32, 95, 0 | 0.008750 / 0.006461 | 0.005698 / 0.004849 |
| 32, 95, 16 | 0.006025 / 0.005290 | 0.002503 / 0.002401 |
| 128, 383, 0 | 0.217752 / 0.145864 | 0.194149 / 0.159897 |
| 128, 383, 0 repeat | 0.218010 / 0.143126 | 0.181419 / 0.163935 |
| 128, 383, 128 | 0.162789 / 0.143200 | 0.148455 / 0.127486 |
| 128, 383, 128 repeat | 0.162960 / 0.147641 | 0.131640 / 0.121307 |
| 256, 767, 0 | 1.4402 / 1.0634 | 1.1929 / 1.0916 |
| 256, 767, 0 repeat | 1.3913 / 1.1658 | 1.1893 / 1.0485 |
| 256, 767, 128 | 1.1195 / 1.0656 | 0.7898 / 0.7294 |
| 256, 767, 128 repeat | 1.1150 / 0.9916 | 0.8024 / 0.7515 |

For N=128 M=0 rectangular, the 20-sample repeat was 1.189/1.221 ms versus
0.757/0.725 ms. For full-order N=128 the conditional rectangular transpose
regressed in both runs; at N=256 its result varied by run. On N=256 B=128,
the conditional/reference DUCC ratios were 19.31/22.58, compared with
26.33/32.21 for the original; the repeat was 19.40/22.95 versus 27.06/30.20.

The separate instrumented synthesis diagnostic counted the exact scalar
predicate for active steps. Its host callbacks are absent from the production
path and from all timings. Fraction of direct recoveries: N=32 full-order
rectangular 49/96 and B=16 241/336; N=128 full-order rectangular 36/384 and
B=128 36/768; N=128 M=0 rectangular 384/384; N=256 full-order rectangular
643/1536 and B=128 2435/5376. Padded ring lanes can conservatively force the
fallback. Counts are frequency, not time attribution.

The [IR archive](hlo_text.tar.gz) comes from a separate N=32 B=16 process.
Optimized synthesis contains a scalar conditional with `ldexp`/`power` in
the fallback branch and a direct branch. Compiler-reported temporary bytes
at N=256 B=128 were 20,987,536/29,116,424 for the conditional versus
20,987,332/28,870,408 for the original. These are not peak live memory.
Memory preflight reported 30,150,049,792 available bytes before N=256.

The conditional and original N=256 runs had the same reported relative L2
errors, 3.62e-13 and 5.96e-13; peak-scaled maxima were 7.38e-12 and
3.98e-12. Eight focused tests passed, including threshold shifts in both
directions, zeros, subnormals, mixed blocks, poles, near-turning points,
NaN isolation, JVP/VJP and angle gradients. The L=2700 M=400 theta=0.15
recovery fixture and the N=1024 degree-3071 selected-ring fixture passed.
The full x64 suite passed 222 tests.
GPU, actual JAX worker count, backend compilation count and peak live memory
remain unmeasured.

Decision: retain the conditional as an explicit experimental option, with the
original default. It repeatedly helps the measured B=128 full-order cases,
but the rectangular transpose regressed at N=128; no N=512 or GPU default is
qualified. Next: L5.
