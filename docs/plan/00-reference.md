# 00 · Freeze behavior and measurement

**Input** — Read references.md and validation.md. No algorithm dependencies.

1. Create minimal package metadata, documented test setup and separate reference dependencies. Keep the library importable without healpy or DUCC. Inventory top-level and documented submodule exports by inspecting installed healpy, including deprecated aliases. Record signatures, defaults, exceptions, data requirements, mutability, test owner and status for each. Label display-only exclusions explicitly.
2. Build reusable pytest fixtures for analytic modes, seeded packed alms with real m=0, maps, T/Q/U and masks. Generate tiny independent direct spherical-harmonic sums using SciPy with explicit angle ordering. Store provenance and regeneration instructions. Resolve reference data licenses before committing fixtures.
3. Build the benchmark runner described in validation.md. Collect healpy and DUCC baselines before timing candidate functions. Record missing native sources and obtain them for algorithm review where available.

**Tests and exit** — Run reference-only tests twice in fresh processes. Match the NSIDE 2 fixture, constant monopole, a complex m=1 mode, uniform adjoint scaling and one polarized example. Compare direct sums, healpy and DUCC. Probe iteration defaults, spin-zero signs, invalid M, UNSEEN, masked arrays and output shapes. Exercise the timing runner on healpy alm2map, map2alm, ang2pix and alm2cl. Deliver the ledger, fixture manifest and raw baseline records. Resolve any disagreement affecting the next task before using it as an oracle.
