# 01 · Geometry and coefficient storage

**Needs 00.** Implement documented size/order helpers, check_max_nside, ringinfo, pix2ring, Alm methods and resize_alm. Leave angle conversion to 08.

1. Distinguish RING and NESTED validity. Derive 12N² pixels and 4N−1 rings. Return internal arrays for colatitude, sine, cosine, first longitude, length and zero-based start. Keep public ring numbering separate. Compute polar angles stably from sine and cosine.
2. Pack by increasing m then ℓ. Index = m(2L+1−m)/2 + ℓ. Size = (M+1)(2L+2−M)/2. Use wide intermediates. Define inverse lookup and copy only shared modes when resizing. Make geometry reusable without allocating full maps.

**Tests and exit** — Mirror test_pixelfunc.py ring and size cases and test_sphtfunc.py test_getlm_overflow and test_resize_alm. Exhaust small valid index pairs and truncated M. Compare invalid sizes, negative inputs, non-power-of-two RING and large metadata-only cases above 32-bit limits. Verify contiguous starts, mirrored lengths, total pixels, and every descriptor against DUCC sht_info and healpy ringinfo. Benchmark vectorized Alm.getidx/getlm and ringinfo. Deliver a documented plan layout consumed unchanged by 02 and 03.
