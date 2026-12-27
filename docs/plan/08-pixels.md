# 08 · Pixel geometry and ordering

**Needs 01.** Work in the following independently testable slices. Mirror test_pixelfunc.py and use DUCC healpix as a second oracle.

1. Implement ang2vec, vec2ang, pix2ang, ang2pix, pix2vec and vec2pix for RING. Preserve radians, lonlat degrees, broadcasting and pole handling. Test pixel centers exhaustively through N=16, random angles, wraparound, poles, |cosθ|=2/3 and small offsets on either side of boundaries. Compare exact ties to the installed reference.
2. Add face coordinates, xyf2pix, pix2xyf, ring2nest, nest2ring, nest=True and reorder via integer bit interleaving. Check every small pixel round trip, invalid NESTED resolutions, face seams and sparse large 64-bit indices. Check multi-map permutations and dtypes.
3. Add max_pixrad, boundaries, get_all_neighbours, get_interp_weights and get_interp_val. Match neighbor order, missing entries, corner ordering, step subdivision and polar interpolation. Test constant fields, weights summing to one, pixel centers, seam continuity and absent neighbors without accidental negative indexing.

**Exit** — Compare each slice directly with equivalent healpy calls for scalar, broadcast and million-element batches. Test JIT, vectorization, invalid input handling and gradients of continuous interpolation away from discontinuities. Record host validation differences under tracing.
