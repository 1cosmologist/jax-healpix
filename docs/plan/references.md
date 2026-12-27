# Reference findings and reading list

## Inspected locally

Use the Python executable under `/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python` throughout. The environment contains Python 3.12, healpy 1.18.1, ducc0 0.37.1, JAX and jaxlib 0.9.0.1, NumPy 2.2.5, SciPy 1.15.2, Astropy 7.0.2 and pytest 9.0.2. JAX reported one CPU device. Freeze **installed healpy 1.18.1** as the initial behavioral reference. Treat newer versions as separate compatibility targets.

| Evidence | How to use it |
|---|---|
| Environment `lib/python3.12/site-packages/healpy/__init__.py`, `pixelfunc.py`, `sphtfunc.py` | Export inventory, validation, component dispatch, defaults and LSQR conventions |
| Sibling checkout `../healpy` at 0b1f498, especially `src/_sphtools.pyx`, `src/_healpy_sph_transform_lib.cc`, `src/_query_disc.pyx` and `test/` | Native wrapper behavior and regression cases. Check differences against installed release before adopting expectations |
| Environment `include/libsharp/sharp.h`, `sharp_geomhelpers.h`, `sharp_almhelpers.h` and `include/healpix_cxx/alm_healpix_tools.h` | Geometry, strides, packing, weights, synthesis Y, adjoint Yᵀ, analysis YᵀW and derivatives |
| Installed `ducc0.healpix.Healpix_Base(N, "RING").sht_info()` and `ducc0.sht` docstrings | Independent geometry and stage oracles. Pass only keywords accepted by each stage |

DUCC's NSIDE 2 geometry returned ring lengths [4,8,8,8,8,8,4], zero-based starts [0,4,12,20,28,36,44] and first longitudes [π/4,π/8,0,π/8,0,π/8,π/4]. Use this as a small diagnostic fixture. DUCC accepts a component axis even for spin zero. Compare `synthesis` with `alm2map` and area-scaled `adjoint_synthesis` with uniform `map2alm(iter=0)`. The rectangular-grid analysis routine has different sampling assumptions.

The wrapper adds one to ring corrections, sets iteration count to zero for full pixel weights and gives spin zero a special sign. The installed LSQR wrapper scales positive-m real and imaginary parts by √2. Lock these details down with executable probes in 00.

## Source depth and provenance

The sibling checkout's HEALPix submodule is unpopulated, but the matching source
distributions were downloaded on 2026-12-27 and their SHA-256 hashes matched the
installed conda recipes. The archives are in `/private/tmp` and the extracted
sources are under `/private/tmp/jax-healpix-reference-sources`; both may be removed by the OS. Use
the URLs and hashes below to recover them. The healpy sdist includes HEALPix
and libsharp sources. The separate release-tag archive provides the 1.18.1
documentation, absent from the sdist. The inventory was checked against its
autosummary entries. Obtaining these sources does not imply a full native
kernel review.

| Archive | SHA-256 | License evidence |
|---|---|---|
| [healpy 1.18.1 sdist](https://pypi.org/packages/source/h/healpy/healpy-1.18.1.tar.gz) | `ce59ebf3266fb32225e3f7531c3ca40b41d31954ca7b930a6766cc027ed7ebec` | Installed conda recipe lists GPL-2.0-only; inspect bundled HEALPix and libsharp licenses separately. |
| [DUCC 0.37.1 sdist](https://pypi.org/packages/source/d/ducc0/ducc0-0.37.1.tar.gz) | `bdcf53ecd3112e8079ff1783783df92aaba19fe271385d5157736d85335a46d1` | Installed conda recipe lists GPL-2.0-or-later. |
| [healpy 1.18.1 release-tag archive](https://github.com/healpy/healpy/archive/refs/tags/1.18.1.tar.gz) | `875511b2184e5e2d4631d8d779580248e27ff503a2c26b09b3ef185b80edfd74` | Release source and documentation; no content copied into this project. |

Derive numerical kernels from documented mathematics and verify with
independent fixtures. Review redistribution terms for upstream code, tests and
data separately before copying any of them. The current generated fixture
manifest is [tests/FIXTURES.md](../../tests/FIXTURES.md).

- [healpy source and tests](https://github.com/healpy/healpy/tree/1.18.1) and [API](https://healpy.readthedocs.io/en/1.18.1/)
- [DUCC source](https://gitlab.mpcdf.mpg.de/mtr/ducc) and [SHT interfaces](https://mtr.pages.mpcdf.de/ducc/sht.html)
- [libsharp source](https://github.com/Libsharp/libsharp) and [algorithm paper](https://arxiv.org/abs/1303.4945)
- [HEALPix conventions](https://healpix.sourceforge.io/doc/html/intro_HEALPix_conventions.htm) and [JAX benchmarking](https://docs.jax.dev/en/latest/benchmarking.html)
