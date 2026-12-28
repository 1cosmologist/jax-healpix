# L1 hemisphere pairing

The baseline is the general, rectangular degree scan captured by
[P0](../p0_baseline/README.md). The candidate is the explicit HEALPix path in
`src/jax_healpix/_latitude.py`, with the same scaled degree recurrence and
separate even/odd accumulators. It evaluates 2N rings (including the equator)
instead of 4N−1; for the default tile at N=128, 256 and 512, this is 256,
512 and 1024 recurrence lanes instead of 512, 1024 and 2048 padded lanes.
The arbitrary-angle path remains available and is not dispatched by length.

All timings use the P0 machine and environment, seed 1729, FP64, L=M=3N−1,
tile size 256, and five samples per direction. Each variant was run in its
own process, on the same project-generated HEALPix angles and random inputs;
each was independently checked against DUCC. The paired function derives its
geometry from NSIDE while the general function receives theta explicitly.
Geometry setup, compilation, transfers, first execution, p95, host-to-host
measurements, errors and compiler memory are in the JSON records. Example:

```sh
export JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
PYTHON=/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python
"$PYTHON" benchmarks/latitude.py --nside 128 --tile-size 256 --threads 1 --samples 5 --theta-source project --path general --output /private/tmp/general128.json
"$PYTHON" benchmarks/latitude.py --nside 128 --tile-size 256 --threads 1 --samples 5 --theta-source project --path paired --output /private/tmp/paired128.json
"$PYTHON" benchmarks/latitude_pairing_cost.py --nside 128 --samples 5 --output /private/tmp/overhead128.json
"$PYTHON" -m pytest -q -p no:cacheprovider
```

The full x64 suite passed 194 tests. The affected latitude and benchmark
timing tests also passed before the final additional batch test. New checks
cover N=1, non-power-of-two N=5, ragged tiles, truncated orders, multiple
batch axes, individual parities, north/south/equator impulses, complex
adjoints, JIT, input JVP/VJP, independent angle derivatives in both general
directions and isolation of NaNs across orders.

| N | Direction | General median | Paired median | Paired / general | Paired / DUCC |
|---|---|---:|---:|---:|---:|
| 128 | synthesis | 237.450 ms | 186.326 ms | 0.785 | 38.34 |
| 128 | transpose | 232.297 ms | 125.664 ms | 0.541 | 31.52 |
| 256 | synthesis | 1.678 s | 1.348 s | 0.803 | 41.60 |
| 256 | transpose | 1.736 s | 0.962 s | 0.554 | 37.36 |
| 512 | synthesis | 15.284 s | 9.117 s | 0.596 | 31.39 |
| 512 | transpose | 18.093 s | 8.762 s | 0.484 | 37.63 |

In fresh-process N=128 repeats, synthesis medians were 275.985/217.758 ms
(general/paired) and transpose medians were 278.755/144.757 ms. The ratios
were 0.789 and 0.519. Both candidate and DUCC times varied across runs;
the paired comparison is therefore reported per run, not against an older
machine timing. The N=512 control p95s were 16.863 and 18.355 s; paired
p95s were 9.442 and 8.907 s. All raw data are retained in this directory.

At N=128, [the single-tile diagnostic](overhead128.json) scanned the same
256 recurrence rings in 118.194 ms with one accumulator, versus 188.474 ms
with two accumulators and reconstruction of both hemispheres. The 70.280 ms
difference combines the extra accumulator, output and reconstruction costs;
it is not an exclusive measurement of either operation. Compiler-reported
temporaries were 5,531,912 and 7,891,272 bytes respectively.

At N=256 the general versus paired compiler temporary reports were
23,659,016 versus 26,800,712 bytes for synthesis and 31,612,352 versus
34,753,984 bytes for transpose. At N=512 they were 72,481,288 versus
78,764,616 bytes and 97,825,216 versus 104,108,480 bytes, respectively.
These are not peak live-memory measurements.
The N=256 paired relative L2 errors were 3.62e-13 and 5.96e-13, against
3.66e-13 and 5.99e-13 for the general path. At N=512 the paired values were
9.42e-13 and 8.05e-13, against 9.48e-13 and 8.11e-13; paired peak-scaled
maximum errors were 2.16e-11 and 5.25e-12. No GPU, actual JAX worker count,
backend compilation count or peak live memory was measured. Before the N=512
run, `psutil.virtual_memory()` reported 68,719,476,736 total and
29,870,014,464 available bytes. Existing N=512 compiler reports were below
100 MB of temporary storage; this is not a peak-memory guarantee.

Decision: retain pairing as an explicit internal HEALPix path in both
directions, with the general path as the arbitrary-angle control. No composed
transform default is selected until step 04. Next: L2 order blocks.
