# Geometry and coefficient layout

The step 01 geometry implementation lives in `jax_healpix.pixelfunc`; packed
coefficient helpers live in `jax_healpix.sphtfunc`. The corresponding healpy
names are also exported at the package top level. The functions require no
healpy or DUCC at runtime. Enable `JAX_ENABLE_X64=1` before importing or tracing
when using the JAX geometry, alm-index and resize operations. They raise if x64
is disabled, rather than silently narrowing indices. Import never changes the
caller’s JAX configuration. Size and order metadata helpers run on the host.

## Ring descriptor contract for steps 02 and 03

`ring_geometry(nside)` builds a `RingGeometry` named tuple in RING order. Each
field is a one-dimensional device array with `4*nside-1` entries in north to
south order. Fields are `theta` (colatitude), `sintheta`, `costheta`, `phi0`
(first pixel longitude), `length` (pixel count), and `start` (zero-based first
pixel index). Angles are FP64 radians and counts and offsets are signed 64-bit
integers. Ring array position zero corresponds to public ring number one. The
plan uses O(NSIDE) storage, not a map-sized allocation. Polar sine is computed
directly, and `theta = atan2(sintheta, costheta)` avoids losing polar accuracy.

`ringinfo(nside, rings)` returns the healpy tuple `(start, length, costheta,
sintheta, shifted)` for a one-dimensional integer array of one-based rings.
`phi0` is `pi / length` for shifted rings and zero otherwise. `pix2ring` accepts
one-dimensional zero-based RING or NESTED pixel indices and returns one-based
rings. NSIDE and ordering must be static in compiled calls. RING accepts
positive integral NSIDE up to 2**29, including non-powers of two; NESTED
requires a power of two. The API checks concrete pixel and ring ranges eagerly;
compiled callers must supply valid values because Python exceptions cannot be
raised from these JAX kernels. Eager validation of a device array may transfer
its values to the host. The shared ring calculation and full-plan construction
use JAX-compiled kernels. JAX caches their executables by static NSIDE, input
shape, dtype and device; the first call for a new signature incurs compilation.
Keep the returned `RingGeometry` to reuse its device arrays across transforms.
`ring_geometry` is an internal plan interface, not a healpy API.

## Packed coefficients

Packed coefficients are ordered by increasing `m`, then `ell`. Index
`m*(2*lmax+1-m)//2 + ell` applies equally to full and truncated order layouts;
the latter contain `(mmax+1)*(2*lmax+2-mmax)//2` elements. `Alm.getidx` and
`Alm.getlm` accept broadcastable JAX arrays, work under JIT and batching, and
use signed 64-bit indices. `getlm` checks concrete indices, with valid indices
required inside JIT. Extremely large layouts use an exact integer inverse;
layouts exceeding signed 64-bit indexing are rejected. `getsize` and `getlmax`
are host metadata functions. `resize_alm` takes static limits and returns new
arrays, retaining only shared modes and zero-filling new ones. A 2D input
returns a list of components. It is differentiable and supports JIT.

The compatibility ledger records remaining differences from healpy, including
array types, validation behavior, and unqualified contracts. No transform or
angle conversion is implemented by this step.
