# jax-healpix

This project is building a JAX-native implementation of HEALPix, using
healpy 1.18.1 as its initial compatibility reference. Geometry and packed-alm
layout helpers, pixel geometry and ordering, and FP64 RING scalar synthesis
and uniform analysis are available. Polarization and iterative analysis are not yet implemented.
Plotting and display projections are outside its scope.

See the [roadmap](docs/plan/README.md), [task tracker](docs/plan/tracker.md),
[validation contract](docs/plan/validation.md),
[compatibility inventory](docs/compatibility.md), and
[geometry and coefficient layout](docs/layout.md).
[Pixel geometry](docs/pixels.md) describes the supported subset and limits.
[Longitude](docs/longitude.md) and [latitude](docs/latitude.md) document the
internal transform operators; [scalar transforms](docs/scalar.md) describes
the supported public subset and its limits.
Reference fixtures and benchmark instructions are documented in
[tests/FIXTURES.md](tests/FIXTURES.md) and [benchmarks/README.md](benchmarks/README.md).

## Test setup

Use `/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python` and its installed
dependencies. From the project root, run:

```sh
JAX_ENABLE_X64=1 /Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python -m pytest -q
```

Pytest adds `src` to the import path. For an editable installation in a suitable
environment, use `python -m pip install -e '.[test,reference]'`. The `test`
extra contains pytest; the `reference` extra is separate from runtime
dependencies and pins the initial healpy and DUCC versions. The package uses
Meson through the `meson-python` build backend; pip installs build requirements
in an isolated environment, which may require network access. The conda
environment already contains the test and reference packages, but not
`meson-python`. Set `JAX_ENABLE_X64=1` before starting Python for FP64 checks;
the package does not change JAX's global precision setting.
