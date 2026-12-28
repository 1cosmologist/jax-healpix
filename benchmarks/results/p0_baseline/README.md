# P0 stage baseline

This is the unmodified implementation at HEAD
`168bcac5abc1057bceae16f62d2aaf78e408e499`, plus the pre-existing working
tree changes captured in [tracked.patch](tracked.patch) and
[untracked.tar.gz](untracked.tar.gz). [status.txt](status.txt) and
[untracked.txt](untracked.txt) list those changes. Reconstruct only in a
separate clean checkout: apply the patch against HEAD and extract the archive
at the checkout root. The patch SHA-256 is
`b65c66cdf138399f753afe773ccc0e4f501ffb11a4f2edf2bcee6f730d8eec59`;
the archive SHA-256 is
`1306621b8c9892c32dbd822581b0caf64e932e10e4ba8851e73ecbe3a412c4af`.
No algorithm changes were made for P0.

The machine was an Apple M1 Max, macOS 27.2.1 arm64, JAX/jaxlib 0.9.0.1,
DUCC 0.37.1, NumPy 2.2.5 and conda Python 3.12.10. JAX used CPU device
`TFRT_CPU_0`; no GPU was measured. The random seed was 1729, JAX x64 was
enabled, and OMP/OPENBLAS and DUCC were set to one thread. JAX's actual
worker count is unknown.

Run these commands in separate fresh shells without competing benchmarks,
after setting the same environment in each shell. Use a new output directory
for every variant; the following commands must not overwrite these records.

```sh
export PYTHON=/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python
export JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
OUT=$(mktemp -d /private/tmp/jax-healpix-p0.XXXXXX)
"$PYTHON" -m pytest -q -p no:cacheprovider tests/test_latitude.py tests/test_longitude.py
"$PYTHON" -m pytest -q -p no:cacheprovider
"$PYTHON" benchmarks/latitude.py --nside 128 --tile-size 256 --threads 1 --samples 5 --output "$OUT/latitude128.json"
"$PYTHON" benchmarks/longitude.py --nside 16 --threads 1 --samples 20 --output "$OUT/longitude16.json"
"$PYTHON" benchmarks/results/p0_baseline/profile_reuse.py "$OUT"
```

For IR, use fresh benchmark processes with `XLA_FLAGS=--xla_dump_to=$OUT/hlo`;
the latitude process used `--accuracy-only` and the longitude process used
the same benchmark arguments as above. The [IR archive](hlo_text.tar.gz)
retains before-optimization and CPU-optimized text for both stage directions
and longitude regions. [cpu_trace.json.gz](cpu_trace.json.gz) is a JAX CPU
profile of two warm calls per direction, recorded separately by the profile
script. The profiler uses a closed-over theta array; timed latitude instead
passes theta as a device argument. Profile events can overlap on workers, so
their durations cannot be added as a wall-time breakdown.

## Measurements

The affected tests passed (59), as did the full x64 suite (180). All timed calls were checked against DUCC before
timing. Raw records contain timings, distributions, transfers, compilation,
and accuracy diagnostics: [latitude](latitude128.json),
[longitude](longitude16.json), [latitude IR run](latitude128_hlo.json),
[longitude IR run](longitude16_hlo.json). Time units below are milliseconds.
Longitude regions are separate diagnostic wrappers, not components to add
up to obtain full-map time.

| Stage | Warm median / p95 | Host-to-host median | DUCC median | JAX / DUCC | Lower / compile |
|---|---:|---:|---:|---:|---:|
| Latitude synthesis, N=128 | 233.401 / 235.066 | 233.527 | 5.017 | 46.53 | 66.921 / 104.954 |
| Latitude transpose, N=128 | 229.707 / 230.980 | 230.793 | 3.901 | 58.88 | 36.604 / 102.007 |
| Longitude equator analysis, N=16 | 0.050 / 0.069 | 0.098 | 0.011 | 4.60 | 20.943 / 38.307 |
| Longitude equator synthesis, N=16 | 0.053 / 0.060 | 0.105 | 0.011 | 5.01 | 15.614 / 50.024 |
| Longitude caps analysis, N=16 | 0.095 / 0.127 | 0.168 | 0.028 | 3.39 | 68.143 / 188.204 |
| Longitude caps synthesis, N=16 | 0.127 / 0.162 | 0.185 | 0.028 | 4.52 | 115.723 / 335.189 |
| Longitude full analysis, N=16 | 0.101 / 0.136 | 0.169 | 0.038 | 2.69 | 83.811 / 169.554 |
| Longitude full synthesis, N=16 | 0.148 / 0.177 | 0.212 | 0.037 | 3.96 | 117.207 / 312.361 |

Latitude relative L2 errors were 2.09e-13 and 1.67e-13, with peak-scaled
maximum errors 3.63e-12 and 9.13e-13. The compiler reported 8,685,064 and
11,482,048 temporary bytes respectively, not measured peak live memory.
These quick CPU controls are not production parity measurements. The
existing operators have no separate reusable geometry plan; its construction
time and resident bytes therefore do not apply. Geometry work included during
tracing and compilation is not separately timed.

The [reuse check](reuse.json) tested two different same-shape inputs per
direction against DUCC, and observed one Python trace per JIT. It does not
measure backend compilation count. The latitude optimized IR has a 384-step
degree loop with exponent-recovery `power`, a synthesis coefficient gather,
transpose scatter and copies. Full-map longitude has 16 FFT lengths at N=16:
4 through 64 in steps of 4. The optimized full analysis/synthesis texts are
201,177/353,358 bytes, respectively; their unoptimized texts are
126,514/209,248 bytes. Latitude optimized synthesis/transpose texts are
111,375/115,533 bytes; their unoptimized texts are 69,822/71,777 bytes.
These text sizes are not executable sizes.

In the CPU trace, two latitude synthesis calls took 492 ms within their
annotation and transpose took 499 ms. The largest named HLO event aggregates
were `multiply_add_fusion` (203 ms) and `convert_multiply_fusion` (191 ms),
respectively; other observed events include selection, division, copies,
gather and reduction. The 1 ms longitude annotations are too short for
reliable attribution here. Aggregated worker events can overlap and include
profiler overhead; they do not establish exclusive costs or percentages.

Actual JAX worker and backend compilation counts, per-call peak live memory,
GPU performance, and full healpy-equivalent performance remain unmeasured.
No default was selected: the N=256 and N=512 comparisons and memory preflight
are required before selecting an optimized default. Next: L1 hemisphere
pairing, after approval of its own plan.
