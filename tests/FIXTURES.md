# Reference fixture manifest

The reference tests generate their inputs in memory; no external fixture files
or upstream test data are redistributed. The deterministic seed is 1729, using
NumPy's `default_rng` as provided by the reference environment. The environment
and versions are listed in [references](../docs/plan/references.md).

| Fixture | Construction and purpose |
|---|---|
| `reference_sky` | NSIDE 2, RING, L=3; three seeded complex128 packed coefficient arrays with real m=0 and zero E/B modes for ell < 2; three seeded float64 maps and a mask at pixels 0, 11 and 32. |
| Analytic scalar modes | A monopole with a00=sqrt(4π), and a single complex a21=0.7-0.4i; remaining coefficients are zero. |
| RING geometry | DUCC's ring descriptors expanded to per-pixel colatitude and longitude, checked against healpy pixel centers and the explicit NSIDE 2 lengths, starts and longitude offsets in the test. |
| Direct scalar sums | `scipy.special.sph_harm_y(ell, m, theta, phi)` with colatitude `theta` first and longitude `phi` second. Synthesis counts m=0 once and adds twice the real part for m>0; analysis sums conjugate harmonics with uniform pixel area. Both use DUCC pixel centers, independent of either transform. |
| Scalar grid | Seeded skies and packed coefficients for NSIDE 1, 2, 4, 8 and 16; L=0, 1, 2N and 3N−1; M=0, floor(L/2) and L. |
| Layout probes | `test_reference_pixelfunc.py` checks ring descriptors and packed indices, including a metadata-only index above 32 bits. |

Regenerate and verify the in-memory fixtures in a fresh process with:

```sh
MPLCONFIGDIR=/private/tmp/mpl-jax-healpix XDG_CACHE_HOME=/private/tmp \
JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python -m pytest -q \
  tests/test_reference_pixelfunc.py tests/test_reference_sphtfunc.py
```

The calculations and test inputs are written for this project from the stated
mathematical conventions. healpy, DUCC, NumPy and SciPy run locally as test
dependencies; their source code and datasets are not copied into the fixtures.
