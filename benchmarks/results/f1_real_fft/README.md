# F1: real FFT longitude experiment

The original complex-FFT kernels are the control; the half-spectrum kernels
are the candidate. Analysis now defaults to the real FFT. Synthesis retains
the complex FFT because the full-map real inverse regressed at N=256 and 512.
Both remain available through the private `_fft_method` argument. This is a
CPU stage decision, not a claim of end-to-end healpy or GPU parity.

Runs used conda Python 3.12.10, JAX 0.9.0.1, DUCC 0.37.1, NumPy 2.2.5,
Apple M1 Max CPU, x64, seed 1729, M=3N-1 and OMP/OPENBLAS/DUCC thread
settings of one. The actual JAX worker count is unknown. Each direction is
checked against DUCC on the same inputs before timing. Each timed record uses
three warmups and 20 synchronized samples; candidate and control ran in
separate fresh processes. Regional wrappers do not include full-map assembly.

The [source snapshot](sources.tar.gz) contains the F1 kernels, tests and
benchmark runners; SHA-256
`faacb3221a6bcbd2c586165f5e90c04796edc5f4310a81a3dede610e74f7d113`.
The first large runs preceded the default selection and optional repeat flags;
all timed calls selected their FFT method explicitly. Early records omit the
seed metadata field, but the runner used seed 1729 in every run.

```sh
export JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
PYTHON=/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python
"$PYTHON" -m pytest -q -p no:cacheprovider tests/test_longitude.py
"$PYTHON" -m pytest -q -p no:cacheprovider
"$PYTHON" benchmarks/longitude.py --nside 256 --threads 1 --samples 20 --fft-method complex --output /private/tmp/f1-complex.json
"$PYTHON" benchmarks/longitude.py --nside 256 --threads 1 --samples 20 --fft-method real --output /private/tmp/f1-real.json
"$PYTHON" benchmarks/longitude_f1_gradients.py --nside 16 --batch 4 --samples 20 --output /private/tmp/f1-gradients.json
```

The [raw records](.) contain each sample, p95, transfers, lowering, compilation,
first execution, compiler memory and errors by ring and order. Repeat the two
stage commands with N=16 and 512 for the other main workloads. The files with
`analysis_repeat` or `synthesis_repeat` use `--region full` and `--direction`
to repeat the named direction on the same seeded inputs. The `m0` records
add `--mmax 0 --region full --direction map2leg`. The three gradient records
are separate fresh-process batch-4 repetitions.

## CPU measurements

Times are synchronized warm full-map medians in milliseconds. DUCC values are
from the real-FFT runs. The paired measurements are independent processes;
they do not compare against a composed healpy transform.

| N | Direction | Complex | Real | Real / complex | DUCC | Real / DUCC |
|---|---|---:|---:|---:|---:|---:|
| 16 | analysis | 0.161 | 0.134 | 0.833 | 0.049 | 2.742 |
| 16 | synthesis | 0.185 | 0.141 | 0.761 | 0.049 | 2.876 |
| 256 | analysis | 7.069 | 4.295 | 0.608 | 7.096 | 0.605 |
| 256 | synthesis | 9.494 | 9.625 | 1.014 | 7.774 | 1.238 |
| 512 | analysis | 30.406 | 19.403 | 0.638 | 32.535 | 0.596 |
| 512 | synthesis | 35.940 | 37.911 | 1.055 | 31.463 | 1.205 |

The full-map analysis repeats gave real/complex ratios of 0.635 and 0.683
at N=256 and 512. The synthesis repeats gave 1.077 and 1.068, respectively.
At N=256 with M=0, analysis medians were 4.017 ms complex and 2.100 ms real.
At N=512 the individual real-FFT regional ratios were 0.687/0.797 for the
equator and 0.708/0.589 for the caps (analysis/synthesis). Their separate
assembly costs cannot be added to predict the full result; the cause of the
full-map synthesis regression is not isolated. Full analysis compilation at
N=256 was 3.066/3.329 s and at N=512 6.159/6.583 s (complex/real).

At N=512 the summed per-ring complex-spectrum storage for one full map is
50,331,648 bytes for the control and 25,198,576 for the candidate. Compiler
temporary buffers were 83,960,000/52,010,000 bytes for full analysis and
156,550,000/61,860,000 bytes for full synthesis, rounded to 10 kB. These are
not measured peak live memory; spectra across groups are not all necessarily
resident simultaneously. Per-call peak memory, GPU and actual compilation
counts remain unmeasured.

## Correctness and derivatives

Both methods were checked independently against direct sums and DUCC for
N=1, 2, 4, 5, 8 and 16 with zero, low, Nyquist and aliased orders. Tests
include shifted rings, DC, Nyquist, endpoint impulses, sinusoids, high-order
collisions, packed-real adjoints, FP32, JIT, batches, input reuse, JVPs and
reverse-mode directional differences. At N=512, full real-FFT relative L2
errors against DUCC were 3.56e-16/3.66e-16, with peak-scaled maximum errors
4.9e-15/1.8e-14 (analysis/synthesis).

The N=16 batch-4 gradient diagnostic verifies each candidate value and input
gradient against the complex control. In three runs the batched analysis
real/complex warm ratios were 1.15, 0.81 and 0.96: these small timings are
variable, so no batch speedup is claimed. The first run's compiler-reported
analysis-gradient temporaries were 1,575,824/1,503,632 bytes (complex/real).
Gradient buffers and performance at larger sizes remain unqualified.

The full suite passed 295 tests with the independently documented [L5
near-pole expected failure](../l5_paired_recurrence/README.md). The later
default-selection test passed separately. No existing accuracy tolerance was
relaxed.
