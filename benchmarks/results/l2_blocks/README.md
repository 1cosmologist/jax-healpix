# L2 order-block experiment

The baseline is the L1 paired rectangular scan. The candidate uses fixed
order blocks, computes diagonal seeds once per tile, and advances relative
degree in static 16-step chunks. A scalar conditional bypasses a chunk when
every order in that block has passed L. Synthesis accumulates locally per
block; transpose writes valid contributions into the shared packed output.
The original path remains the default and an explicit `order_block_size`
selects the experimental path. The general arbitrary-angle operators also
support it.

Reconstruct the [P0 baseline](../p0_baseline/README.md) in a clean checkout
and overlay [candidate_sources.tar.gz](candidate_sources.tar.gz) to reproduce
the tested L2 sources, including the L1 implementation. Its SHA-256 is
`4eff63cb6ba095fbc74b0c06e810fe96a46c79b86834aa6852e53d060c839436`.
Runs used the P0 machine, x64, one-thread environment and DUCC setting, seed
1729, project angles, paired geometry, tile size 256 and L=3N−1. Each
configuration ran in a separate process and was verified against DUCC.
JSON files contain warm and host-to-host distributions, accuracy by
ring/order/degree, transfer and compilation times, and compiler temporaries.

```sh
export JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
PYTHON=/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python
"$PYTHON" benchmarks/latitude.py --nside 32 --mmax 95 --tile-size 256 --threads 1 --samples 20 --theta-source project --path paired --output /private/tmp/control.json
"$PYTHON" benchmarks/latitude.py --nside 32 --mmax 95 --tile-size 256 --threads 1 --samples 20 --theta-source project --path paired --order-block-size 16 --output /private/tmp/blocked.json
"$PYTHON" -m pytest -q -p no:cacheprovider tests/test_latitude_blocks.py
"$PYTHON" -m pytest -q -p no:cacheprovider
```

Vary `--mmax` among 0, 47 and 95 and `--order-block-size` among 1, 8, 16,
32 and 64 for the recorded N=32 cases. The N=128 full-order cases used widths
16, 32, 64 and 128 and five samples; other cases used 20. Below, times are
warm medians in milliseconds, synthesis / transpose. Omitted block sizes
were not measured for that case.

The full x64 suite passed 214 tests, including schedule coverage, both
directions against DUCC, JIT, batches, adjoints, input and angle gradients,
nonfinite isolation and high-degree polar seed recovery.

| N, M | Rectangular | B=1 | B=8 | B=16 | B=32 | B=64 | B=128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32, 0 | 0.152 / 0.168 | 0.175 / 0.187 | 1.002 / 0.856 | 1.707 / 1.531 | 3.374 / 2.946 | 6.431 / 5.746 | — |
| 32, 47 | 4.870 / 3.429 | — | 4.854 / 4.144 | 4.392 / 3.897 | 6.460 / 5.189 | 6.753 / 5.859 | — |
| 32, 95 | 9.582 / 6.617 | — | 6.908 / 5.992 | 6.096 / 5.335 | 6.869 / 6.038 | 8.857 / 7.893 | — |
| 128, 383 | 229.522 / 144.149 | — | — | 379.501 / 290.470 | 289.570 / 297.410 | 202.840 / 166.680 | 175.960 / 146.480 |

Fresh-process repeats at N=32, M=95 gave 9.365/6.619 ms for the control
and 6.367/5.431 ms for B=16. At N=128 they gave 221.05/152.78 ms for the
control and 170.27/154.75 ms for B=128. Relative to DUCC, the first N=128
B=128 run was 27.6× in each direction, versus 31.2×/27.8× for the control;
the repeated runs were 25.9×/30.1× and 32.6×/28.8× respectively. The
transpose difference is within the observed variability, while synthesis
improved in both runs. The worst relative L2 error across the recorded
comparisons was 2.09e-13 and the worst peak-scaled maximum error 3.64e-12.

The following schedule counts are per ring tile. The full block grid includes
padding in its last block; `scanned` counts all degree/order lanes in chunks
that execute, including lanes masked as invalid. `valid` counts true pairs.

| L, M, B | Executed / possible chunks | Scanned | Valid | Padded lanes |
|---|---:|---:|---:|---:|
| 95, 0, 1 | 6 / 6 | 96 | 96 | 0 |
| 95, 0, 16 | 6 / 6 | 1,536 | 96 | 1,440 |
| 95, 47, 16 | 15 / 18 | 3,840 | 3,480 | 360 |
| 95, 95, 16 | 21 / 36 | 5,376 | 4,656 | 720 |
| 383, 383, 128 | 48 / 72 | 98,304 | 73,920 | 24,384 |

The [lowered and optimized IR archive](hlo_text.tar.gz) comes from separate
N=32 accuracy-only processes. The optimized blocked synthesis has a scalar
conditional around a 16-trip degree loop, nested inside six-chunk and
six-block loops. Its optimized synthesis/transpose texts are 206,476/176,313
bytes versus 145,493/124,593 for the control. These text sizes are not
executable sizes; the CPU backend reported generated-code size as zero.

At N=128, compiler temporaries for B=128 were 6,696,196/7,233,160 bytes,
versus 7,891,272/8,719,104 for the control. At N=32, M=0, B=16 they rose
from 5,448/6,416 to 92,036/92,552 bytes. These reports do not measure peak
live memory, batching or gradient storage. No GPU or actual JAX worker count
was measured, and the compiled schedule's operation counts are not times.

Decision: retain the rectangular default and the explicit block comparison
path. B=16 is beneficial for both measured N=32 full-order directions;
B=128 repeatedly helps N=128 full-order synthesis. Do not use the blocked
path automatically: M=0 and some widths regress badly, and the N=128
transpose gain is within noise. N=256 and N=512, peak memory and GPU results
remain open before any production default is chosen. Next: L3.
