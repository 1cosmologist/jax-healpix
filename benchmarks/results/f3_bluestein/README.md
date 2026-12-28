# F3: single-ring Bluestein accuracy gate

The candidate's single-ring DFT and chirp layout are implemented as isolated
internal functions, documented in [bluestein.md](../../../docs/bluestein.md).
The production longitude stages still use exact-length FFTs. The F3 strict
elementwise check fails for one pixel of a large shifted, highly aliased ring;
the existing exact FFT fails the same check at that pixel. **F4 is skipped**
under the queue's failed-prerequisite rule. This decision preserves the
stricter check even though the documented large-output global budgets pass.

The direct DFT suite covers both signs, real and complex inputs, batched
inputs, DC and impulses, lengths 4, 12, 16, 20, 28, 44, 52, 68, 124 and
1028, and two convolution lengths for each. Ring length 12 is not NSIDE 3.
Additional checks cover shifted phases, aliases above twice the ring length,
JIT reuse, JVP/VJP, plan validation and input precision. The large shifted
synthesis discrepancy is retained as an expected-failure fixture for each
method; no tolerance was relaxed.
The Meson install into a temporary prefix imported and exercised the installed
Bluestein module.
The focused suite passed 55 tests with two expected failures; the full suite
passed 375 tests with those two and the earlier L5 expected failure.

The [source snapshot](sources.tar.gz) overlays the
[F2 snapshot](../f2_geometry/README.md) and has SHA-256
`8169ba0b6fadd2c7c1b08cde688506a0f07dd602c29e436d82f278725313dd34`.

## Large-ring failure

The fixture uses ring length 1028, phase 0.17, M=2061, seed 1729, complex128
inputs and one-thread DUCC. With P=4096, the compiled candidate's error at
pixel 654 was 2.508e-12, and the exact control's was 2.463e-12. Both exceed
the original `atol=1e-12, rtol=1e-11` elementwise threshold at that pixel.
The maximum absolute errors occurred at pixel 405: 3.979e-12 candidate and
4.007e-12 control. The candidate's worst analysis order was 1685, but analysis
had no elementwise violations. Candidate/control agreement passed the strict
check in both directions. P=8192 reproduced the same failing synthesis pixel.
The [P=4096](n1028_p4096_compiled_accuracy.json) and
[P=8192](n1028_p8192_compiled_accuracy.json) records include both controls,
failure indices and global errors.

At P=4096, candidate analysis/synthesis relative L2 errors against DUCC were
1.435e-14/1.475e-14 and peak-scaled maxima were 4.754e-14/1.387e-14. Both
are below the large-output bounds of 1e-10 and 1e-9, respectively. These
global results do not erase the stricter elementwise failure. The timed
runner aborts at the exact-control synthesis check before timing the large
candidate; the diagnostic records each method separately.

## Reproduction and small-ring measurements

Runs used conda Python 3.12.10, JAX 0.9.0.1, DUCC 0.37.1, NumPy 2.2.5,
Apple M1 Max CPU, x64, seed 1729 and OMP/OPENBLAS/DUCC thread settings of
one. Actual JAX worker count and per-call peak live memory are unknown.

```sh
export JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
PYTHON=/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python
"$PYTHON" -m pytest -q -p no:cacheprovider tests/test_bluestein.py
"$PYTHON" -m pytest -q -p no:cacheprovider
"$PYTHON" benchmarks/bluestein.py --nphi 1028 --padding 1 --threads 1 --samples 20 --output /private/tmp/f3-strict.json
"$PYTHON" benchmarks/bluestein_accuracy.py --nphi 1028 --padding 1 --output /private/tmp/f3-diagnostic.json
```

The strict benchmark command is expected to exit with the documented exact
control failure. Repeat the diagnostic with `--padding 2` for the second
convolution length. The [small-ring raw records](.) contain DUCC-verified
20-sample timings, compilation, setup, temporary buffers and errors for ring
lengths 4, 12, 20, 28, 44 and 68, including two padding lengths at 20.
These single-ring measurements are noisy and do not evaluate batched caps or
establish healpy/GPU performance. A separate accuracy investigation is
needed before reopening F4; do not bypass the gate by loosening tolerances.
