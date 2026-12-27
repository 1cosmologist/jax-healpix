# 12 · FITS interoperability

**Needs 01 and 08.** Implement a host-only Astropy boundary. Do not require healpy at runtime. Use temporary directories for all writes.

1. Implement read_map and write_map. Support field selection, single and multiple components, sparse explicit indices, missing pixels, ordering conversion, precision and byte order. Preserve coordinate, unit and user headers and match overwrite rules.
2. Implement read_alm and write_alm using FITS explicit harmonic indices and the internal packed layout. Support multiple HDUs, M < L and requested mmax returns. Add read_cl and write_cl with spectrum ordering preserved.
3. Document host return types and device transfer points. Check file handles, path-like inputs, HDU objects and optional memory mapping where supported.

**Tests and exit** — Mirror test_fitsfunc.py, especially partial maps, IDL layout, three components, mixed dtypes and L=256/M=128 alms. For each format read healpy-written files and have healpy read candidate-written files. Check semantic headers, indices, data, invalid files and overwrite refusal. Test with healpy absent in the candidate process. Benchmark equivalent healpy reads and writes on the same storage, separating filesystem cache effects and device transfers.
