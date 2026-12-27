# 11 · Rotate directions, maps and coefficients

**Needs 06 and 08.** Use test_rotator.py and test_sphtfunc.py rotation cases.

1. Implement dir2vec, vec2dir, Rotator construction, coordinate matrices, Euler conventions, composition, inverse and angle_ref. Inventory public rotator helpers. Resolve frame constants on host. Test known axes, Galactic/equatorial/ecliptic conversions, degrees, radians, lonlat, poles and composition order.
2. Implement rotate_alm using stable degree-wise Wigner rotations without storing all degree matrices. Check active/passive convention with a single m under a z rotation. Compare matrix and angle forms with healpy and DUCC rotate_alm. Test identity, inverse, norm per degree for full M, truncated layouts, complex64 and mutation of writable NumPy inputs. Provide a documented functional path for immutable device arrays.
3. Implement Rotator map rotation in harmonic and pixel space. Account for the local polarization basis when interpolating Q/U. Compare a dipole and pure E sky with healpy. Bound interpolation error against that reference separately from harmonic error.

**Exit** — Require orientation and sign tests in addition to norm preservation. Run JIT, batching and continuous-angle gradient checks away from singularities. Benchmark healpy vector, alm and both map rotation methods including peak memory.
