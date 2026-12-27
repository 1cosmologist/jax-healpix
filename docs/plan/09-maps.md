# 09 · Map utilities and regions

**Needs 08.** Split by the three groups below. Each group needs a separate comparison against its healpy functions.

1. Implement UNSEEN, ma, mask_good/bad, maptype, get_map_size, get_nside, ud_grade and monopole/dipole fits and removals. Use host masked-array conversion and fixed-shape device masks. Test tolerance near UNSEEN, all-invalid regions, known dipoles, galactic cuts, dtype, ordering, pess and power scaling, partial children and copy behavior. Mirror test_pixelfunc.py.
2. Implement query_disc, query_strip and query_polygon with ring bounds or hierarchical pruning. Separate fixed-capacity JIT results with count and explicit overflow from compact public results. Avoid full-sky scans for tiny discs at high N. Mirror test_query_disc.py. Compare exact indices, order, buff, inclusive and fact semantics, pole crossings, longitude wrap, invalid polygons and both orderings. Cross-check tiny center-based queries by brute force.
3. Cover hotspots, dist2holes and numerical line_integral_convolution where exported. Check plateaus, masked neighbors, empty masks, distance limits, deterministic texture inputs and polarization orientation. Use test_line_integral_convolution.py for numeric results. Exclude rendering.

**Exit** — Run eager and fixed-shape JIT tests, map invariants and healpy benchmarks for ud_grade, fits, small and large regions and each ancillary kernel. Include result compaction and host copies separately. Record any unresolved variable-length or mutation behavior.
