# Pixel geometry and ordering

`ang2pix`, `pix2ang`, `pix2vec` and `vec2pix` convert positions and pixel
centers in RING and NESTED ordering. `ang2vec` and `vec2ang` convert
directions without a pixelization. `xyf2pix`, `pix2xyf`, `ring2nest` and
`nest2ring` convert face coordinates and ordering; `reorder` applies the
permutation to the final axis of one or more maps. NSIDE must be a power of
two for NESTED ordering.

`boundaries` returns Cartesian vectors for corners and optionally subdivided
edges; `max_pixrad` returns the maximum center-to-corner angle.
`get_all_neighbours` returns eight neighbors in healpy's order, with -1 for a
missing neighbor. It crosses face seams in continuous face coordinates before
converting back to pixels. `get_interp_weights` and `get_interp_val` use the
two nearest rings and average the four polar pixels at the poles.

The implementation uses JAX arrays and requires x64; enable it before calling
or tracing these functions. NSIDE, ordering, `lonlat` and boundary `step` are
static when tracing. Coordinates broadcast, and pixel arrays can have any shape.
Angles are colatitude and longitude in radians. With `lonlat=True`, the angle
functions instead accept or return longitude and latitude in degrees.
`ang2vec` returns vectors in the last axis. `vec2ang` flattens its input into
rows of three, matching healpy's output shape for a single vector and for
arrays of vectors; a zero vector has NaN colatitude.

Polar conversion retains the sine of the colatitude to avoid loss of precision
at large NSIDE. Direction conversions and interpolation are differentiable
away from singularities and pixel/ring boundaries. Pixel indices and
permutations are discrete and have no useful gradient.

## Compatibility limits

- NSIDE must be a scalar integer, unlike healpy's broadcastable NSIDE arrays.
  Results are immutable JAX arrays. Inputs are converted to FP64 or int64;
  outputs and multidimensional `ang2vec` layout can differ from healpy's
  NumPy return types and axis reversal.
- Concrete invalid NSIDE, pixel indices, colatitudes and zero or nonfinite
  `vec2pix` vectors raise. Value checks do not run inside JAX traces, so traced
  inputs must be valid. Other exception behavior is not fully qualified.
  NumPy masked arrays are not supported by `reorder` or `get_interp_val`.
- Floating-point rounding can select different adjacent `vec2pix` pixels for
  directions exactly on a boundary. At exact pixel centers interpolation can
  return different zero-weight neighbors and a different placement of the
  nonzero weight; interpolated values agree in the tested cases. Expected
  failures track both differences.
- See the [tracker](plan/tracker.md) and [benchmark results](../benchmarks/results/pixels_08a/README.md)
  for tested cases and performance limits. Neither GPU performance nor
  complete API compatibility has been qualified.
