"""HEALPix size helpers and fixed-shape RING geometry kernels.

Geometry is indexed by one-based rings and zero-based pixels, as in healpy.
JAX integer geometry requires x64; enable it before calling these functions.
"""

import math
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

_MAX_NSIDE = 1 << 29


def _require_x64():
    """Prevent silent truncation of HEALPix's 64-bit indices and angles."""
    if not jax.config.jax_enable_x64:
        raise RuntimeError("HEALPix geometry requires JAX_ENABLE_X64=1")


def _validate_nside(nside, nest=False):
    """Validate a static NSIDE at the host boundary."""
    if not isinstance(nside, (int, np.integer)):
        raise ValueError(f"{nside} is not a valid nside parameter")
    nside = int(nside)
    if nside <= 0 or nside > _MAX_NSIDE or (nest and nside & (nside - 1)):
        raise ValueError(f"{nside} is not a valid nside parameter")
    return nside


def _check_values(value, condition, message):
    """Raise for invalid concrete arrays; compiled callers must supply valid values."""
    if not isinstance(value, jax.core.Tracer) and not np.all(np.asarray(condition)):
        raise ValueError(message)


def isnsideok(nside, nest=False):
    """Return whether NSIDE is integral, positive, and valid for the ordering.

    RING accepts non-powers of two; NESTED requires a power of two.
    """
    a = np.asarray(nside)
    with np.errstate(invalid="ignore", over="ignore"):
        valid = np.isfinite(a) & (a == np.floor(a)) & (a > 0) & (a <= _MAX_NSIDE)
        if nest:
            integer = np.where(valid, a, 0).astype(np.int64)
            valid &= (integer & (integer - 1)) == 0
    return bool(valid) if valid.ndim == 0 else valid


def isnpixok(npix):
    """Return whether a pixel count equals 12 times an integer squared.

    Like healpy, zero is accepted. This host metadata helper accepts arrays.
    """
    if isinstance(npix, (int, np.integer)):
        value = int(npix)
        return value >= 0 and 12 * math.isqrt(value // 12)**2 == value
    values = np.asarray(npix)
    if np.issubdtype(values.dtype, np.integer):
        quotient = np.maximum(values, 0) // 12
        root = np.sqrt(quotient).astype(np.int64)
        root += (root + 1)**2 <= quotient
        root -= root**2 > quotient
        result = (values >= 0) & (values % 12 == 0) & (root**2 == quotient)
    else:
        with np.errstate(invalid="ignore"):
            nside = np.sqrt(values / 12.0)
            result = nside == np.floor(nside)
    return bool(result) if result.ndim == 0 else result


def nside2npix(nside):
    """Return 12 * nside**2, without validating NSIDE, matching healpy."""
    if isinstance(nside, np.integer):
        nside = int(nside)
    elif isinstance(nside, np.ndarray) and np.issubdtype(nside.dtype, np.integer):
        nside = nside.astype(np.int64)
    return 12 * nside * nside


def get_min_valid_nside(npix):
    """Return the smallest power-of-two NSIDE accommodating ``npix`` pixels."""
    if npix <= 0:
        raise ValueError("pixel count must be positive")
    if npix < 4:
        raise ValueError("negative shift count")
    minimum = (int(npix) + 11) // 12
    root = math.isqrt(minimum)
    if root * root < minimum:
        root += 1
    return 1 << (root - 1).bit_length()


def npix2nside(npix):
    """Return the NSIDE for a scalar pixel count, or raise for an invalid size."""
    if not isnpixok(npix):
        raise ValueError("Wrong pixel number (it is not 12*nside**2)")
    return math.isqrt(int(npix) // 12)


def nside2order(nside):
    """Return the NESTED resolution order for a valid power-of-two NSIDE."""
    return _validate_nside(nside, nest=True).bit_length() - 1


def order2nside(order):
    """Return 2**order after checking the NESTED NSIDE limit."""
    nside = 1 << order
    if not np.all(isnsideok(nside, nest=True)):
        raise ValueError(f"{nside} is not a valid nside parameter")
    return nside


def order2npix(order):
    """Return the pixel count at the specified NESTED resolution order."""
    return nside2npix(order2nside(order))


def npix2order(npix):
    """Return the NESTED resolution order for a scalar pixel count."""
    return nside2order(npix2nside(npix))


class RingGeometry(NamedTuple):
    """Static RING plan: theta, sin(theta), cos(theta), phi0, length, start.

    Arrays have length 4*nside-1 and are ordered north to south. Starts are
    zero-based pixel offsets; phi0 is the longitude of the first pixel.
    """
    theta: jax.Array
    sintheta: jax.Array
    costheta: jax.Array
    phi0: jax.Array
    length: jax.Array
    start: jax.Array


@partial(jax.jit, static_argnums=0)
def _ring_fields(nside, ring):
    """Compute RING fields in a reusable compiled, map-free kernel."""
    ring = jnp.asarray(ring, dtype=jnp.int64)
    nr = jnp.minimum(ring, 4 * nside - ring)
    polar = nr < nside
    cap_start = 2 * nr * (nr - 1)
    length = jnp.where(polar, 4 * nr, 4 * nside)
    north_start = jnp.where(polar, cap_start, 2 * nside * (nside - 1) + (nr - nside) * 4 * nside)
    start = jnp.where(ring <= 2 * nside, north_start, 12 * nside * nside - north_start - length)
    x = nr.astype(jnp.float64) / nside
    polar_delta = x * x / 3.0
    north_cos = jnp.where(polar, 1.0 - polar_delta, (2.0 / 3.0) * (2.0 - x))
    costheta = jnp.where(ring > 2 * nside, -north_cos, north_cos)
    sintheta = jnp.where(polar, jnp.sqrt(polar_delta * (2.0 - polar_delta)), jnp.sqrt(jnp.maximum(0.0, 1.0 - costheta * costheta)))
    shifted = polar | (((ring + nside) & 1) == 0)
    return start, length, costheta, sintheta, shifted


def ringinfo(nside, ring):
    """Return (start, length, cos(theta), sin(theta), shifted) for 1-based rings.

    ``ring`` is a one-dimensional integer array. Values are checked eagerly;
    callers of a compiled function must supply rings in [1, 4*nside-1].
    """
    _require_x64()
    nside = _validate_nside(nside)
    # Validate concrete inputs on the host without dispatching separate JAX
    # comparisons. A traced array, including a list of tracers, is not checked.
    if isinstance(ring, (list, tuple)) and any(
        isinstance(value, jax.core.Tracer) for value in jax.tree.leaves(ring)
    ):
        ring = jnp.asarray(ring)
    if isinstance(ring, jax.core.Tracer):
        if ring.ndim != 1 or not jnp.issubdtype(ring.dtype, jnp.integer):
            raise ValueError("ring must be a one-dimensional integer array")
    else:
        values = np.asarray(ring)
        if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
            raise ValueError("ring must be a one-dimensional integer array")
        if np.any((values < 1) | (values >= 4 * nside)):
            raise ValueError("ring number out of range")
        if not isinstance(ring, jax.Array):
            ring = values
    return _ring_fields(nside, ring)


@partial(jax.jit, static_argnums=0)
def _make_ring_geometry(nside):
    """Build all plan fields together in a reusable compiled kernel."""
    rings = jnp.arange(1, 4 * nside, dtype=jnp.int64)
    start, length, costheta, sintheta, shifted = _ring_fields(nside, rings)
    return RingGeometry(jnp.arctan2(sintheta, costheta), sintheta, costheta,
                        jnp.where(shifted, jnp.pi / length, 0.0), length, start)


def ring_geometry(nside):
    """Build the reusable, map-free RING descriptor for a static NSIDE.

    ``theta`` uses atan2(sin, cos) to retain accuracy near both poles. This
    internal plan is shared by longitude and latitude transforms.
    """
    _require_x64()
    return _make_ring_geometry(_validate_nside(nside))


def _nested_xy(pix, nside):
    """Decode NESTED Morton bits into face-local x and y coordinates."""
    face = pix // (nside * nside)
    within = pix % (nside * nside)
    x = jnp.zeros_like(within)
    y = jnp.zeros_like(within)
    for bit in range(nside.bit_length() - 1):
        x = x | (((within >> (2 * bit)) & 1) << bit)
        y = y | (((within >> (2 * bit + 1)) & 1) << bit)
    return face, x, y


def pix2ring(nside, pix, nest=False):
    """Return one-based ring numbers for zero-based pixel indices.

    NSIDE and ordering are static. Invalid pixels raise eagerly; compiled
    callers must supply values in range. Both RING and NESTED are supported.
    """
    _require_x64()
    nside = _validate_nside(nside, nest)
    pix = jnp.asarray(pix)
    if pix.ndim != 1 or not jnp.issubdtype(pix.dtype, jnp.integer):
        raise ValueError("pix must be a one-dimensional integer array")
    _check_values(pix, (pix >= 0) & (pix < 12 * nside * nside), "pixel index out of range")
    pix = pix.astype(jnp.int64)
    if nest:
        face, x, y = _nested_xy(pix, nside)
        return (2 + face // 4) * nside - x - y - 1
    cap = 2 * nside * (nside - 1)
    north_pix = jnp.minimum(pix, 12 * nside * nside - 1 - pix)
    # Estimate the cap ring from 2*r*(r+1), then correct rounding at boundaries.
    r = ((jnp.sqrt(1.0 + 2.0 * north_pix.astype(jnp.float64)) + 1.0) / 2.0).astype(jnp.int64)
    r = jnp.where(2 * r * (r - 1) > north_pix, r - 1, r)
    r = jnp.where(2 * r * (r + 1) <= north_pix, r + 1, r)
    north_ring = jnp.where(north_pix < cap, r, nside + (north_pix - cap) // (4 * nside))
    return jnp.where(pix < 6 * nside * nside, north_ring, 4 * nside - north_ring)
