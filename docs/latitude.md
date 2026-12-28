# Scalar latitude transform contract

The internal functions in `jax_healpix._latitude` connect packed, m-major
scalar coefficients to the ring modes used by the
[longitude operators](longitude.md). They are stage operators, not healpy
public APIs, and do not apply pixel-area or quadrature weights.

`alm_to_modes(alm, theta, lmax, mmax)` accepts complex128 coefficients with
shape `(..., nalm)` and returns complex128 modes with shape
`(..., ntheta, mmax+1)`. `modes_to_alm(modes, theta, lmax, mmax)` applies the
complex transpose, returning the same packed layout. The one-dimensional
colatitude array is shared across batch axes; for HEALPix pass the `theta`
field of `ring_geometry(nside)`. The functions include imaginary m=0 values;
the real-map longitude synthesis ignores that component. Neither function
changes its inputs. The degree and order limits and tile size are static for
JIT. JAX x64 must be enabled, and complex64 is currently rejected rather than
treated as a qualified lower-precision transform.

The latitude basis is the normalized complex spherical harmonic at longitude
zero, including the Condon–Shortley phase. Each output is a sum of this real
basis against the matching order of the input. Therefore the two operators
are adjoints for the complex inner product, and also for the packed-real inner
products that weight positive orders by two. Their outputs do not themselves
include the longitude stage's positive-order factor of two.

The recurrence keeps each diagonal seed and each pair of consecutive degree
states on a shared power-of-two scale. It restores the scale only when
contracting a degree, so a seed below the floating-point range can grow into a
representable harmonic. For each ring tile, it first scans the scaled diagonal
seeds, then scans degrees while updating all orders together. It contracts each
degree immediately; forward evaluation does not allocate a ring-by-degree-by-
order table. The recurrence states use O(tile size × number of orders) storage;
the transpose accumulates tile outputs without retaining a table of per-tile
alms. Reverse-mode differentiation can require additional storage. The default ring
tile has at most 256 rings and can be changed with `tile_size`. The scan still
evaluates inactive order/degree pairs and does not skip polar work. Step 05 is
responsible for scaling and production performance qualification.

The internal `healpix_alm_to_modes(alm, nside, lmax, mmax)` and
`healpix_modes_to_alm(modes, nside, lmax, mmax)` explicitly select fixed
HEALPix RING geometry. They evaluate the recurrence on the northern rings and
equator only, and use even/odd degree parity to reconstruct the south or to
form the exact unweighted transpose. The equator occurs once. These paths do
not accept arbitrary angles; use the general operators above when angles can
vary independently or need derivatives. Both variants preserve complex m=0,
batch axes and the same packed layouts.

For internal comparisons, all four operators accept the static keyword
`order_block_size`. A positive width selects a compiled block traversal of
orders; `None` retains the rectangular control. The block path generates
scaled diagonal seeds once per tile, bypasses wholly inactive degree chunks,
and supports the same input and angle derivatives. It is experimental: the
best width and direction depend on workload, and no automatic dispatch is
selected. See the [optimization tracker](plan/tracker.md) for measurements.

The static internal keyword `scaling_fast_path=True` selects a conditional
scale-recovery experiment. It uses the stored recurrence value directly only
when all active exponents in the tile or order block are zero; otherwise it
uses the original scaled recovery. It does not change recurrence rescaling.
The default remains the original recovery while the measured per-direction
tradeoffs and untested larger or GPU workloads remain open.

Individual modes are checked against SciPy and both directions against DUCC,
including a degree-2700 polar turning-point test. High-resolution comparisons
and limitations are recorded in the [tracker](plan/tracker.md); benchmark
commands and raw records are described in [benchmarks](../benchmarks/README.md).
