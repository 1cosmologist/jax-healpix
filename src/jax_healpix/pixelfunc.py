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


def _pixel_nside(nside, nest):
    """Validate a static NSIDE for the requested ordering."""
    _require_x64()
    return _validate_nside(nside, nest=nest)


def _pixel_indices(nside, ipix):
    """Validate arbitrary-shaped concrete pixel indices and return int64."""
    pix = jnp.asarray(ipix)
    if not jnp.issubdtype(pix.dtype, jnp.integer):
        raise ValueError("pixel indices must be integers")
    _check_values(pix, (pix >= 0) & (pix < 12 * nside * nside), "pixel index out of range")
    return pix.astype(jnp.int64)


def _pixel_location(nside, ipix):
    """Return sin(theta), cos(theta), and phi for arbitrary-shaped pixels."""
    pix = _pixel_indices(nside, ipix)
    ring = pix2ring(nside, pix.reshape(-1)).reshape(pix.shape)
    start, length, costheta, sintheta, shifted = _ring_fields(nside, ring)
    phi = (pix - start + jnp.where(shifted, 0.5, 0.0)) * (2 * jnp.pi / length)
    return sintheta, costheta, phi


def _direction_to_face(nside, z, phi, sintheta):
    """Locate a direction in a HEALPix face and its integer face coordinates."""
    za = jnp.abs(z)
    tt = jnp.mod(phi, 2 * jnp.pi) / (0.5 * jnp.pi)
    ascending = jnp.floor(nside * (0.5 + tt - 0.75 * z)).astype(jnp.int64)
    descending = jnp.floor(nside * (0.5 + tt + 0.75 * z)).astype(jnp.int64)
    a_face, d_face = ascending // nside, descending // nside
    equator_face = jnp.where(a_face == d_face, (a_face & 3) + 4,
                             jnp.where(a_face < d_face, a_face & 3, (d_face & 3) + 8))
    equator_x = jnp.mod(descending, nside)
    equator_y = nside - jnp.mod(ascending, nside) - 1

    quadrant = jnp.minimum(jnp.floor(tt).astype(jnp.int64), 3)
    fraction = tt - quadrant
    distance = jnp.where(za > 0.99, sintheta / jnp.sqrt((1 + za) / 3),
                         jnp.sqrt(jnp.maximum(0.0, 3 * (1 - za))))
    a = jnp.minimum(nside - 1, jnp.floor(nside * fraction * distance).astype(jnp.int64))
    d = jnp.minimum(nside - 1, jnp.floor(nside * (1 - fraction) * distance).astype(jnp.int64))
    north = z >= 0
    polar_face = quadrant + jnp.where(north, 0, 8)
    polar_x = jnp.where(north, nside - d - 1, a)
    polar_y = jnp.where(north, nside - a - 1, d)
    equatorial = za <= 2 / 3
    return (jnp.where(equatorial, equator_x, polar_x),
            jnp.where(equatorial, equator_y, polar_y),
            jnp.where(equatorial, equator_face, polar_face))


def _interleave_bits(value):
    """Spread the low 29 bits into the even positions of an int64."""
    value = (value | (value << 16)) & 0x0000FFFF0000FFFF
    value = (value | (value << 8)) & 0x00FF00FF00FF00FF
    value = (value | (value << 4)) & 0x0F0F0F0F0F0F0F0F
    value = (value | (value << 2)) & 0x3333333333333333
    return (value | (value << 1)) & 0x5555555555555555


def _face_to_nested(nside, x, y, face):
    """Encode face coordinates as a NESTED index."""
    return face * (nside * nside) + _interleave_bits(x) + (_interleave_bits(y) << 1)


def _face_to_ring(nside, x, y, face):
    """Convert face coordinates to ring number and longitude index."""
    ring = (2 + face // 4) * nside - x - y - 1
    start, length, _, _, _ = _ring_fields(nside, ring)
    nr = length // 4
    shift = jnp.where((ring >= nside) & (ring <= 3 * nside), (ring - nside) & 1, 0)
    face_longitude = jnp.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7], dtype=jnp.int64)[face]
    position = (face_longitude * nr + x - y + 1 + shift) // 2 - 1
    return start + jnp.mod(position, length)


def xyf2pix(nside, x, y, face, nest=False):
    """Convert broadcast face coordinates to RING or NESTED pixel indices."""
    nside = _pixel_nside(nside, nest)
    x, y, face = jnp.broadcast_arrays(*(jnp.asarray(v) for v in (x, y, face)))
    if not all(jnp.issubdtype(v.dtype, jnp.integer) for v in (x, y, face)):
        raise ValueError("face coordinates must be integers")
    _check_values(x, (x >= 0) & (x < nside), "x coordinate out of range")
    _check_values(y, (y >= 0) & (y < nside), "y coordinate out of range")
    _check_values(face, (face >= 0) & (face < 12), "face number out of range")
    x, y, face = (v.astype(jnp.int64) for v in (x, y, face))
    return _face_to_nested(nside, x, y, face) if nest else _face_to_ring(nside, x, y, face)


def pix2xyf(nside, ipix, nest=False):
    """Return integer x, y and face coordinates for RING or NESTED pixels."""
    nside = _pixel_nside(nside, nest)
    pix = _pixel_indices(nside, ipix)
    if nest:
        face, x, y = _nested_xy(pix, nside)
        return x, y, face
    sintheta, z, phi = _pixel_location(nside, pix)
    return _direction_to_face(nside, z, phi, sintheta)


def ring2nest(nside, ipix):
    """Convert RING indices to NESTED ordering at power-of-two NSIDE."""
    nside = _pixel_nside(nside, True)
    x, y, face = pix2xyf(nside, ipix)
    return _face_to_nested(nside, x, y, face)


def nest2ring(nside, ipix):
    """Convert NESTED indices to RING ordering at power-of-two NSIDE."""
    nside = _pixel_nside(nside, True)
    pix = _pixel_indices(nside, ipix)
    face, x, y = _nested_xy(pix, nside)
    return _face_to_ring(nside, x, y, face)


def reorder(map_in, inp=None, out=None, r2n=None, n2r=None):
    """Return maps reordered along their final pixel axis.

    Set ``r2n`` or ``n2r``, or give ``inp`` and ``out`` as RING or NESTED.
    NumPy masked arrays are not supported; convert their masks separately.
    """
    _require_x64()
    if np.ma.isMaskedArray(map_in):
        raise NotImplementedError("masked maps must be converted separately")
    maps = jnp.asarray(map_in)
    if maps.ndim < 1:
        raise ValueError("map must have a pixel axis")
    nside = _validate_nside(npix2nside(maps.shape[-1]), nest=True)
    if r2n:
        inp, out = "RING", "NEST"
    if n2r:
        inp, out = "NEST", "RING"
    inp, out = str(inp).upper()[:4], str(out).upper()[:4]
    if inp not in ("RING", "NEST") or out not in ("RING", "NEST"):
        raise ValueError("inp and out must be either RING or NEST")
    if inp == out:
        return maps
    pixels = jnp.arange(maps.shape[-1], dtype=jnp.int64)
    source = nest2ring(nside, pixels) if inp == "RING" else ring2nest(nside, pixels)
    return jnp.take(maps, source, axis=-1)


def _face_position(nside, x, y, face):
    """Convert continuous face coordinates to a unit Cartesian direction."""
    ring = (2 + face // 4) * nside - x - y
    nr = jnp.minimum(jnp.minimum(ring, 4 * nside - ring), nside)
    polar = nr < nside
    delta = (nr / nside)**2 / 3
    north_z = jnp.where(polar, 1 - delta, (2 / 3) * (2 - ring / nside))
    z = jnp.where(ring > 3 * nside, -north_z, north_z)
    radial = jnp.where(polar, jnp.sqrt(jnp.maximum(0., delta * (2 - delta))),
                       jnp.sqrt(jnp.maximum(0., 1 - z*z)))
    face_longitude = jnp.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7], dtype=jnp.int64)[face]
    phi = (face_longitude * nr + x - y) * (jnp.pi / 4) / jnp.where(nr == 0, 1, nr)
    return radial * jnp.cos(phi), radial * jnp.sin(phi), z


def boundaries(nside, pix, step=1, nest=False):
    """Return Cartesian boundary samples in north, west, south, east order.

    For each pixel, the result has shape ``(3, 4 * step)``. Leading pixel
    dimensions are retained. NSIDE, ordering and the positive integer step are
    static during tracing.
    """
    nside = _pixel_nside(nside, nest)
    if not isinstance(step, (int, np.integer)) or step < 1:
        raise ValueError("step must be a positive integer")
    x, y, face = pix2xyf(nside, pix, nest=nest)
    t = jnp.arange(step, dtype=jnp.float64) / step
    dx = jnp.concatenate((1-t, jnp.zeros_like(t), t, jnp.ones_like(t)))
    dy = jnp.concatenate((jnp.ones_like(t), 1-t, jnp.zeros_like(t), t))
    components = _face_position(nside, x[..., None] + dx, y[..., None] + dy, face[..., None])
    return jnp.stack(components, axis=-2)


def max_pixrad(nside, degrees=False):
    """Return the largest angular distance from a pixel center to a corner."""
    nside = _pixel_nside(nside, False)
    center = jnp.stack(_face_position(nside, nside - .5, .5, jnp.int64(0)))
    corner = jnp.stack(_face_position(nside, float(nside), 1., jnp.int64(0)))
    radius = jnp.arctan2(jnp.linalg.norm(jnp.cross(center, corner)), jnp.dot(center, corner))
    return jnp.rad2deg(radius) if degrees else radius


def get_all_neighbours(nside, theta, phi=None, nest=False, lonlat=False):
    """Return eight neighbors in SW, W, NW, N, NE, E, SE, S order.

    Omit ``phi`` to provide pixel indices. Missing neighbors are -1. NSIDE and
    ordering are static, and concrete pixel and angular inputs are validated.
    """
    nside = _pixel_nside(nside, nest)
    pix = _pixel_indices(nside, theta) if phi is None else ang2pix(nside, theta, phi, nest=nest, lonlat=lonlat)
    x, y, face = pix2xyf(nside, pix, nest=nest)
    # Interior neighbors are integer offsets in the face grid. Near a face
    # edge sample just across the edge, then map that direction back to a face.
    shape = (8,) + (1,) * x.ndim
    dx = jnp.array([-1, -1, 0, 1, 1, 1, 0, -1], dtype=jnp.int64).reshape(shape)
    dy = jnp.array([0, 1, 1, 1, 0, -1, -1, -1], dtype=jnp.int64).reshape(shape)
    xx, yy = x[None, ...] + dx, y[None, ...] + dy
    outside_x, outside_y = (xx < 0) | (xx >= nside), (yy < 0) | (yy >= nside)
    cx = jnp.where(xx < 0, -.125, jnp.where(xx >= nside, nside + .125, xx + .5))
    cy = jnp.where(yy < 0, -.125, jnp.where(yy >= nside, nside + .125, yy + .5))
    vx, vy, vz = _face_position(nside, cx, cy, face[None, ...])
    seam = _direction_to_pixel(nside, vz, jnp.arctan2(vy, vx), jnp.hypot(vx, vy))
    inside = _face_to_ring(nside, jnp.clip(xx, 0, nside-1), jnp.clip(yy, 0, nside-1), face[None, ...])
    neighbors = jnp.where(outside_x | outside_y, seam, inside)
    ring_pix = nest2ring(nside, pix) if nest else pix
    direction = jnp.arange(8).reshape(shape)
    north_pole = (face < 4) & (x == nside-1) & (y == nside-1)
    south_pole = (face >= 8) & (x == 0) & (y == 0)
    neighbors = jnp.where((direction == 3) & north_pole, (ring_pix + 2) % 4, neighbors)
    south_start = 12*nside*nside - 4
    neighbors = jnp.where((direction == 7) & south_pole,
                          south_start + (ring_pix-south_start+2) % 4, neighbors)
    before, after = jnp.roll(neighbors, 1, axis=0), jnp.roll(neighbors, -1, axis=0)
    missing = ((direction & 1) == 1) & outside_x & outside_y & ((neighbors == before) | (neighbors == after))
    if nest:
        neighbors = ring2nest(nside, neighbors)
    return jnp.where(missing, -1, neighbors)


def _ring_interpolation_pair(nside, ring, phi):
    """Return the two surrounding pixels and longitude fraction on a ring."""
    start, length, z, radial, shifted = _ring_fields(nside, ring)
    coordinate = jnp.mod(phi, 2*jnp.pi) * (length / (2*jnp.pi)) - 0.5 * shifted
    left = jnp.floor(coordinate).astype(jnp.int64)
    fraction = coordinate - left
    return (start + jnp.mod(left, length), start + jnp.mod(left + 1, length),
            fraction, jnp.arctan2(radial, z))


def get_interp_weights(nside, theta, phi=None, nest=False, lonlat=False):
    """Return four neighboring pixel indices and bilinear interpolation weights.

    If ``phi`` is omitted, ``theta`` is a pixel index. Otherwise the angles
    follow the usual radians or ``lonlat=True`` degree convention. The leading
    output axis has length four; all other dimensions broadcast.
    """
    nside = _pixel_nside(nside, nest)
    if phi is None:
        theta, phi = pix2ang(nside, theta, nest=nest)
    else:
        theta, phi = _to_angles(theta, phi, lonlat)
    z = jnp.cos(theta)
    polar_distance = nside * jnp.sqrt(jnp.maximum(0., 3 * (1 - jnp.abs(z))))
    polar_distance = jnp.where(jnp.abs(z) > .99,
                               nside * jnp.abs(jnp.sin(theta)) / jnp.sqrt((1 + jnp.abs(z)) / 3),
                               polar_distance)
    ring_coordinate = jnp.where(jnp.abs(z) <= 2/3, nside * (2 - 1.5*z),
                                jnp.where(z >= 0, polar_distance, 4*nside - polar_distance))
    upper = jnp.clip(jnp.floor(ring_coordinate).astype(jnp.int64), 0, 4*nside - 1)
    lower = upper + 1
    upper_ring = jnp.clip(upper, 1, 4*nside - 1)
    lower_ring = jnp.clip(lower, 1, 4*nside - 1)
    p0, p1, f0, theta0 = _ring_interpolation_pair(nside, upper_ring, phi)
    p2, p3, f1, theta1 = _ring_interpolation_pair(nside, lower_ring, phi)
    span = jnp.where(theta1 == theta0, 1., theta1 - theta0)
    latitude = (theta - theta0) / span
    pixels = jnp.stack((p0, p1, p2, p3))
    weights = jnp.stack(((1-latitude)*(1-f0), (1-latitude)*f0,
                         latitude*(1-f1), latitude*f1))

    # At each pole interpolate toward the average of the four polar pixels.
    north_fraction = theta / theta1
    north_base = (1 - north_fraction) / 4
    north_pixels = jnp.stack(((p2 + 2) % 4, (p2 + 3) % 4, p2, p3))
    north_weights = jnp.stack((north_base, north_base, north_base + north_fraction*(1-f1),
                               north_base + north_fraction*f1))
    south_fraction = (jnp.pi - theta) / (jnp.pi - theta0)
    south_base = (1 - south_fraction) / 4
    south_start = 12*nside*nside - 4
    south_pixels = jnp.stack((p0, p1, south_start + (p0-south_start+2) % 4,
                              south_start + (p0-south_start+3) % 4))
    south_weights = jnp.stack((south_base + south_fraction*(1-f0), south_base + south_fraction*f0,
                               south_base, south_base))
    pixels = jnp.where(upper == 0, north_pixels, jnp.where(lower == 4*nside, south_pixels, pixels))
    weights = jnp.where(upper == 0, north_weights, jnp.where(lower == 4*nside, south_weights, weights))
    if nest:
        pixels = ring2nest(nside, pixels)
    return pixels, weights


def get_interp_val(m, theta, phi, nest=False, lonlat=False):
    """Interpolate one or more maps at broadcast directions using four pixels."""
    if np.ma.isMaskedArray(m):
        raise NotImplementedError("masked maps must be converted separately")
    maps = jnp.asarray(m)
    if maps.ndim < 1:
        raise ValueError("map must have a pixel axis")
    nside = npix2nside(maps.shape[-1])
    pixels, weights = get_interp_weights(nside, theta, phi, nest=nest, lonlat=lonlat)
    return jnp.squeeze(jnp.sum(jnp.take(maps, pixels, axis=-1) * weights, axis=maps.ndim-1))


def _to_angles(theta, phi, lonlat):
    """Convert optional longitude and latitude in degrees to radians."""
    theta, phi = jnp.broadcast_arrays(jnp.asarray(theta, dtype=jnp.float64),
                                      jnp.asarray(phi, dtype=jnp.float64))
    if lonlat:
        theta, phi = jnp.pi / 2 - jnp.deg2rad(phi), jnp.deg2rad(theta)
    _check_values(theta, (theta >= 0) & (theta <= jnp.pi + 1e-5),
                  "THETA is out of range [0,pi]")
    return theta, phi


def _from_angles(theta, phi, lonlat):
    """Convert colatitude and longitude to the requested angular convention."""
    if lonlat:
        return jnp.rad2deg(phi), 90.0 - jnp.rad2deg(theta)
    return theta, phi


def _direction_to_pixel(nside, z, phi, sintheta):
    """Map unit directions to RING pixels using equatorial and cap coordinates.

    The cap distance uses sin(theta) near a pole, where subtracting cos(theta)
    from one loses the information needed at large NSIDE.
    """
    z, phi, sintheta = jnp.broadcast_arrays(z, phi, sintheta)
    za = jnp.abs(z)
    tt = jnp.mod(phi, 2 * jnp.pi) / (0.5 * jnp.pi)
    jp = jnp.floor(nside * (0.5 + tt - 0.75 * z)).astype(jnp.int64)
    jm = jnp.floor(nside * (0.5 + tt + 0.75 * z)).astype(jnp.int64)
    ring = nside + 1 + jp - jm
    shift = 1 - (ring & 1)
    position = (jp + jm - nside + shift + 1) // 2
    equatorial = 2 * nside * (nside - 1) + (ring - 1) * (4 * nside) + jnp.mod(position, 4 * nside)

    distance = jnp.where(za > 0.99, sintheta / jnp.sqrt((1 + za) / 3),
                         jnp.sqrt(jnp.maximum(0.0, 3 * (1 - za))))
    fraction = tt - jnp.floor(tt)
    jp = jnp.floor(nside * fraction * distance).astype(jnp.int64)
    jm = jnp.floor(nside * (1 - fraction) * distance).astype(jnp.int64)
    ring = jp + jm + 1
    position = jnp.floor(tt * ring).astype(jnp.int64)
    north = 2 * ring * (ring - 1) + position
    south = 12 * nside * nside - 2 * ring * (ring + 1) + position
    return jnp.where(za <= 2.0 / 3.0, equatorial, jnp.where(z >= 0, north, south))


@partial(jax.jit, static_argnums=(0, 3))
def _angle_to_pixel(nside, theta, phi, nest):
    """Keep angle arithmetic in one compiled kernel for consistent boundary ties."""
    # Healpy accepts a small tolerance beyond pi and reflects those directions.
    phi = jnp.where(theta > jnp.pi, phi + jnp.pi, phi)
    if nest:
        x, y, face = _direction_to_face(nside, jnp.cos(theta), phi, jnp.abs(jnp.sin(theta)))
        return _face_to_nested(nside, x, y, face)
    return _direction_to_pixel(nside, jnp.cos(theta), phi, jnp.abs(jnp.sin(theta)))


@partial(jax.jit, static_argnums=(0, 4))
def _vector_to_pixel(nside, x, y, z, nest):
    """Normalize directions and evaluate their containing pixels together."""
    radial = jnp.sqrt(x*x + y*y)
    norm_squared = x*x + y*y + z*z
    inverse_norm = 1 / jnp.sqrt(norm_squared)
    # Rescale exceptionally large or small vectors before squaring.
    scale = jnp.maximum(jnp.maximum(jnp.abs(x), jnp.abs(y)), jnp.abs(z))
    sx, sy, sz = x / scale, y / scale, z / scale
    scaled_radial = jnp.sqrt(sx*sx + sy*sy)
    scaled_inverse_norm = 1 / jnp.sqrt(sx*sx + sy*sy + sz*sz)
    ordinary = jnp.isfinite(norm_squared) & (norm_squared >= jnp.finfo(jnp.float64).tiny)
    unit_z = jnp.where(ordinary, z * inverse_norm, sz * scaled_inverse_norm)
    unit_radial = jnp.where(ordinary, radial * inverse_norm, scaled_radial * scaled_inverse_norm)
    if nest:
        xx, yy, face = _direction_to_face(nside, unit_z, jnp.arctan2(y, x), unit_radial)
        return _face_to_nested(nside, xx, yy, face)
    return _direction_to_pixel(nside, unit_z, jnp.arctan2(y, x), unit_radial)


def ang2vec(theta, phi, lonlat=False):
    """Convert broadcast angles to unit vectors with a final dimension of three.

    Angles are colatitude and longitude in radians, or longitude and latitude
    in degrees when ``lonlat=True``. Values are validated outside JAX traces.
    """
    _require_x64()
    theta, phi = _to_angles(theta, phi, lonlat)
    sintheta = jnp.sin(theta)
    return jnp.stack((sintheta * jnp.cos(phi), sintheta * jnp.sin(phi), jnp.cos(theta)), axis=-1)


def vec2ang(vectors, lonlat=False):
    """Convert vectors to angle arrays, flattening inputs into rows of three.

    A zero vector produces a NaN colatitude, as in healpy. Output angles are
    radians unless ``lonlat=True`` requests longitude and latitude in degrees.
    """
    _require_x64()
    vectors = jnp.asarray(vectors, dtype=jnp.float64).reshape(-1, 3)
    x, y, z = vectors[:, 0], vectors[:, 1], vectors[:, 2]
    theta = jnp.arccos(z / jnp.sqrt(x*x + y*y + z*z))
    phi = jnp.mod(jnp.arctan2(y, x), 2 * jnp.pi)
    return _from_angles(theta, phi, lonlat)


def pix2ang(nside, ipix, nest=False, lonlat=False):
    """Return the center angles of RING or NESTED pixels; flags are static.

    Pixels can have any shape. Invalid concrete values raise; traced inputs
    must be valid.
    """
    nside = _pixel_nside(nside, nest)
    if nest:
        ipix = nest2ring(nside, ipix)
    sintheta, costheta, phi = _pixel_location(nside, ipix)
    return _from_angles(jnp.arctan2(sintheta, costheta), phi, lonlat)


def ang2pix(nside, theta, phi, nest=False, lonlat=False):
    """Return pixels containing broadcast angles in radians or lon/lat degrees.

    NSIDE and flags are static. Concrete colatitudes are validated; compiled
    callers must supply valid angles.
    """
    nside = _pixel_nside(nside, nest)
    theta, phi = _to_angles(theta, phi, lonlat)
    return _angle_to_pixel(nside, theta, phi, nest)


def pix2vec(nside, ipix, nest=False):
    """Return three Cartesian components of RING or NESTED pixel centers."""
    nside = _pixel_nside(nside, nest)
    if nest:
        ipix = nest2ring(nside, ipix)
    sintheta, costheta, phi = _pixel_location(nside, ipix)
    return sintheta * jnp.cos(phi), sintheta * jnp.sin(phi), costheta


def vec2pix(nside, x, y, z, nest=False):
    """Return pixels containing broadcast, nonzero Cartesian vectors.

    Concrete zero and nonfinite vectors are rejected; inputs must be valid
    when traced. NSIDE and ordering are static.
    """
    nside = _pixel_nside(nside, nest)
    x, y, z = jnp.broadcast_arrays(*(jnp.asarray(v, dtype=jnp.float64) for v in (x, y, z)))
    radial = jnp.hypot(x, y)
    norm = jnp.hypot(radial, z)
    _check_values(norm, (norm > 0) & jnp.isfinite(norm), "vectors must be finite and nonzero")
    return _vector_to_pixel(nside, x, y, z, nest)
