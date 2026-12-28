# Ordering and pixel geometry measurements

The [runner](../../pixel_geometry.py) checks each result against healpy 1.18.1
before timing. At NSIDE 256, it measures [scalar](scalar.json) and
[100,000-element](batch.json) coordinate inputs, with three warmups and 20
synchronized samples. Reordering always uses a full 786,432-pixel map.
The prescribed conda environment, JAX 0.9.0.1, x64 and the CPU backend on an
Apple M1 Max were used, with `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`.
Actual JAX worker counts, tuned production settings, GPU, peak live memory
and compilation counts are unknown. The JSON records contain raw samples,
compilation, transfers and compiler-reported buffers.

Median milliseconds for 100,000-element cases, except full-map reorder and
scalar `max_pixrad`:

| Function | healpy | JAX warm device | JAX public host-to-host |
|---|---:|---:|---:|
| `ring2nest` | 1.39 | 0.84 | 7.13 |
| `nest2ring` | 1.29 | 0.48 | 4.85 |
| `pix2xyf` | 0.98 | 1.35 | 5.67 |
| `xyf2pix` | 0.81 | 0.37 | 2.62 |
| `reorder` | 8.46 | 2.55 | 39.61 |
| `boundaries` | 29.55 | 8.95 | 18.55 |
| `get_all_neighbours` | 7.49 | 45.33 | 77.97 |
| `get_interp_weights` | 10.81 | 7.72 | 14.09 |
| `get_interp_val` | 14.79 | 9.71 | 14.44 |
| `max_pixrad` | 0.004 | 0.007 | 1.485 |

The public path includes eager validation and obtaining host results. Its
neighbor call was 10.4 times healpy, while interpolation values were similar
in this run. Scalar calls show substantial dispatch and validation overhead.
No tuned-thread or GPU comparison has been made, and one observation is not a
performance-parity claim. The six basic conversions have separate
[million-element results](../pixels_08a/README.md).
