# RING coordinate conversion measurements

The [runner](../../pixels.py) compares all six conversions with healpy 1.18.1
on seeded inputs at NSIDE 256, checking every result before timing. Each
measurement has three warmups and 20 synchronized samples. Records include raw
samples, compilation, first execution, transfers and compiler-reported buffers.
The runs used the prescribed conda environment, JAX 0.9.0.1, x64 and the CPU
backend on an Apple M1 Max. OpenMP and OpenBLAS thread settings were both one
for [scalar](scalar.json) and [one million](million.json), and four for a
separate [million-element run](million_4threads.json). Actual JAX worker counts
and tuned production settings are unknown; GPU, per-call peak live memory and
actual compilation counts were not measured.

One-thread-setting million-element medians in milliseconds:

| Function | healpy | JAX warm device | JAX public host-to-host |
|---|---:|---:|---:|
| `ang2pix` | 29.73 | 4.50 | 6.27 |
| `pix2ang` | 19.68 | 10.39 | 25.92 |
| `ang2vec` | 42.30 | 11.63 | 14.58 |
| `vec2ang` | 65.56 | 22.97 | 28.62 |
| `pix2vec` | 33.60 | 15.06 | 24.82 |
| `vec2pix` | 64.22 | 8.79 | 11.86 |

Public calls include eager validation and conversion to host results; warm
device calls use compiled, device-resident inputs. At scalar size, public
host-to-host medians were 10.5–118.7 times healpy, with individual healpy
medians between 1.5 and 11.7 microseconds. At one million elements, public
`pix2ang` was 1.32 times healpy. The four-thread-setting timings were similar,
but do not establish actual worker counts. These observations do not establish
CPU or GPU parity; compilation costs and CPU scheduling differ by workload.
