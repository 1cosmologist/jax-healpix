"""Unweighted longitude transforms for fixed HEALPix RING geometry.

The last map axis is in RING pixel order; mode arrays end in (ring, m), with
nonnegative m in ascending order. NSIDE and the maximum order are static under
JIT. These internal operators do not apply pixel-area or quadrature weights.
"""

import operator

import jax.numpy as jnp

from .pixelfunc import _require_x64, _validate_nside, ring_geometry


def _map_to_modes(rings, phi0, mmax):
    """Transform equal-length real rings, including aliased Fourier orders."""
    nphi = rings.shape[-1]
    m = jnp.arange(mmax + 1)
    spectrum = jnp.fft.fft(rings, axis=-1)
    phase = jnp.exp(-1j * phi0.astype(rings.dtype)[..., None] * m)
    return spectrum[..., m % nphi] * phase


def _modes_to_map(modes, phi0, nphi):
    """Synthesize real equal-length rings, accumulating all aliased orders."""
    m = jnp.arange(modes.shape[-1])
    phased = modes * jnp.exp(1j * phi0.astype(modes.real.dtype)[..., None] * m)
    # The zero order is real for a real field and is included only once.
    phased = phased.at[..., 0].set(phased[..., 0].real)
    bins = jnp.zeros((*modes.shape[:-1], nphi), dtype=phased.dtype)
    bins = bins.at[..., m % nphi].add(phased)
    bins = bins.at[..., (-m[1:]) % nphi].add(jnp.conj(phased[..., 1:]))
    return (jnp.fft.ifft(bins, axis=-1) * nphi).real


def _groups(nside):
    """Yield paired cap rings and the equatorial block in map/ring order."""
    for r in range(1, nside):
        length = 4 * r
        north = 2 * r * (r - 1)
        south = 12 * nside * nside - north - length
        yield (r - 1, 4 * nside - r - 1), (north, south), length
    yield tuple(range(nside - 1, 3 * nside)), (2 * nside * (nside - 1),), 4 * nside


def map_to_modes(sky, nside, mmax):
    """Return unnormalized Fourier modes for a real RING map or map batch.

    Input has shape ``(..., 12*nside**2)`` and output has shape
    ``(..., 4*nside-1, mmax+1)``. The forward phase is exp(-i*m*phi0).
    Values are unweighted; arbitrary leading batch axes are supported.
    """
    _require_x64()
    nside = _validate_nside(nside)
    mmax = operator.index(mmax)
    if mmax < 0:
        raise ValueError("mmax must be nonnegative")
    sky = jnp.asarray(sky)
    if sky.ndim < 1 or sky.shape[-1] != 12 * nside * nside:
        raise ValueError("map must have 12*nside**2 pixels on its final axis")
    if not jnp.issubdtype(sky.dtype, jnp.floating):
        raise ValueError("map must have a real floating-point dtype")
    geometry = ring_geometry(nside)
    result = jnp.zeros((*sky.shape[:-1], 4 * nside - 1, mmax + 1),
                       dtype=jnp.result_type(sky.dtype, jnp.complex64))
    for indices, starts, length in _groups(nside):
        if len(starts) == 1:
            rings = sky[..., starts[0]:starts[0] + len(indices) * length]
            rings = rings.reshape((*sky.shape[:-1], len(indices), length))
        else:
            rings = jnp.stack([sky[..., start:start + length] for start in starts], axis=-2)
        ix = jnp.asarray(indices)
        result = result.at[..., ix, :].set(_map_to_modes(rings, geometry.phi0[ix], mmax))
    return result


def modes_to_map(modes, nside):
    """Synthesize real RING maps from nonnegative unweighted ring modes.

    Input has shape ``(..., 4*nside-1, mmax+1)`` and output has shape
    ``(..., 12*nside**2)``. The imaginary part of m=0 is ignored, and each
    positive order contributes its complex-conjugate negative order.
    """
    _require_x64()
    nside = _validate_nside(nside)
    modes = jnp.asarray(modes)
    if modes.ndim < 2 or modes.shape[-2] != 4 * nside - 1 or modes.shape[-1] < 1:
        raise ValueError("modes must end in (4*nside-1, mmax+1)")
    if not jnp.issubdtype(modes.dtype, jnp.complexfloating):
        raise ValueError("modes must have a complex floating-point dtype")
    geometry = ring_geometry(nside)
    result = jnp.zeros((*modes.shape[:-2], 12 * nside * nside), dtype=modes.real.dtype)
    for indices, starts, length in _groups(nside):
        ix = jnp.asarray(indices)
        rings = _modes_to_map(modes[..., ix, :], geometry.phi0[ix], length)
        if len(starts) == 1:
            result = result.at[..., starts[0]:starts[0] + len(indices) * length].set(
                rings.reshape((*modes.shape[:-2], len(indices) * length)))
        else:
            for i, start in enumerate(starts):
                result = result.at[..., start:start + length].set(rings[..., i, :])
    return result
