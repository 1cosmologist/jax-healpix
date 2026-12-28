"""Unweighted longitude transforms for fixed HEALPix RING geometry.

The last map axis is in RING pixel order; mode arrays end in (ring, m), with
nonnegative m in ascending order. NSIDE and the maximum order are static under
JIT. These internal operators do not apply pixel-area or quadrature weights.
"""

import operator

import jax.numpy as jnp

from .pixelfunc import _require_x64, _validate_nside, ring_geometry


def _map_to_modes(rings, phi0, mmax, *, phase=None):
    """Transform equal-length real rings, including aliased Fourier orders."""
    nphi = rings.shape[-1]
    m = jnp.arange(mmax + 1)
    spectrum = jnp.fft.fft(rings, axis=-1)
    if phase is None:
        phase = jnp.exp(-1j * phi0.astype(rings.dtype)[..., None] * m)
    return spectrum[..., m % nphi] * phase


def _modes_to_map(modes, phi0, nphi, *, phase=None):
    """Synthesize real equal-length rings, accumulating all aliased orders."""
    m = jnp.arange(modes.shape[-1])
    if phase is None:
        phase = jnp.exp(1j * phi0.astype(modes.real.dtype)[..., None] * m)
    phased = modes * phase
    # The zero order is real for a real field and is included only once.
    phased = phased.at[..., 0].set(phased[..., 0].real)
    bins = jnp.zeros((*modes.shape[:-1], nphi), dtype=phased.dtype)
    bins = bins.at[..., m % nphi].add(phased)
    bins = bins.at[..., (-m[1:]) % nphi].add(jnp.conj(phased[..., 1:]))
    return (jnp.fft.ifft(bins, axis=-1) * nphi).real


def _map_to_modes_real(rings, phi0, mmax, *, phase=None):
    """Transform real rings with a half spectrum and original-order phases."""
    nphi = rings.shape[-1]
    m = jnp.arange(mmax + 1)
    k = m % nphi
    spectrum = jnp.fft.rfft(rings, axis=-1)
    values = spectrum[..., jnp.minimum(k, nphi - k)]
    values = jnp.where(k > nphi // 2, jnp.conj(values), values)
    if phase is None:
        phase = jnp.exp(-1j * phi0.astype(rings.dtype)[..., None] * m)
    return values * phase


def _modes_to_map_real(modes, phi0, nphi, *, phase=None):
    """Fold signed aliases into a half spectrum before a real inverse FFT."""
    m = jnp.arange(modes.shape[-1])
    k = m % nphi
    if phase is None:
        phase = jnp.exp(1j * phi0.astype(modes.real.dtype)[..., None] * m)
    phased = modes * phase
    values = jnp.where(k > nphi // 2, jnp.conj(phased), phased)
    self_conjugate = (k == 0) | (2 * k == nphi)
    values = jnp.where(self_conjugate, 2 * values.real, values)
    values = values.at[..., 0].set(phased[..., 0].real)
    bins = jnp.zeros((*modes.shape[:-1], nphi // 2 + 1), dtype=phased.dtype)
    bins = bins.at[..., jnp.minimum(k, nphi - k)].add(values)
    return jnp.fft.irfft(bins, n=nphi, axis=-1) * nphi


def _make_phase_table(nside, mmax, dtype):
    """Prepare unique forward phase rows for reuse by both directions.

    One row is shared by each polar ring pair. Two additional rows represent
    the unshifted and shifted equatorial rings. ``dtype`` is the real input
    precision. The returned device array may be passed to compiled calls.
    """
    _require_x64()
    nside = _validate_nside(nside)
    mmax = operator.index(mmax)
    dtype = jnp.dtype(dtype)
    if mmax < 0 or dtype not in (jnp.dtype("float32"), jnp.dtype("float64")):
        raise ValueError("mmax must be nonnegative and dtype float32 or float64")
    phi0 = ring_geometry(nside).phi0
    unique = jnp.concatenate((phi0[:nside - 1], jnp.zeros(1, dtype=phi0.dtype),
                              jnp.max(phi0[nside - 1:3 * nside])[None]))
    return jnp.exp(-1j * unique.astype(dtype)[:, None] * jnp.arange(mmax + 1))


def _check_phase_table(phase_table, nside, mmax, dtype):
    """Validate a reusable table without inspecting its values under JIT."""
    phase_table = jnp.asarray(phase_table)
    if phase_table.shape != (nside + 1, mmax + 1):
        raise ValueError("phase table shape does not match nside and mmax")
    if phase_table.dtype != jnp.result_type(dtype, jnp.complex64):
        raise ValueError("phase table dtype does not match input precision")
    return phase_table


def _group_phase(phase_table, geometry, indices, starts, nside):
    """Select shared phase rows for one polar pair or equatorial block."""
    if len(starts) != 1:
        return phase_table[indices[0]]
    rows = nside - 1 + (geometry.phi0[jnp.asarray(indices)] != 0).astype(jnp.int32)
    return phase_table[rows]


def _groups(nside):
    """Yield paired cap rings and the equatorial block in map/ring order."""
    for r in range(1, nside):
        length = 4 * r
        north = 2 * r * (r - 1)
        south = 12 * nside * nside - north - length
        yield (r - 1, 4 * nside - r - 1), (north, south), length
    yield tuple(range(nside - 1, 3 * nside)), (2 * nside * (nside - 1),), 4 * nside


def map_to_modes(sky, nside, mmax, *, _fft_method="real", _phase_table=None):
    """Return unnormalized Fourier modes for a real RING map or map batch.

    Input has shape ``(..., 12*nside**2)`` and output has shape
    ``(..., 4*nside-1, mmax+1)``. The forward phase is exp(-i*m*phi0).
    Values are unweighted; arbitrary leading batch axes are supported. The
    private ``_fft_method`` option selects a static FFT method; real is the
    default based on the measured CPU workloads. An optional private phase
    table supplies reusable input-independent geometry.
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
    if _fft_method not in ("complex", "real"):
        raise ValueError("unknown FFT method")
    if _phase_table is not None:
        _phase_table = _check_phase_table(_phase_table, nside, mmax, sky.dtype)
    transform = _map_to_modes_real if _fft_method == "real" else _map_to_modes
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
        phase = None if _phase_table is None else _group_phase(_phase_table, geometry, indices, starts, nside)
        result = result.at[..., ix, :].set(transform(rings, geometry.phi0[ix], mmax, phase=phase))
    return result


def modes_to_map(modes, nside, *, _fft_method="complex", _phase_table=None):
    """Synthesize real RING maps from nonnegative unweighted ring modes.

    Input has shape ``(..., 4*nside-1, mmax+1)`` and output has shape
    ``(..., 12*nside**2)``. The imaginary part of m=0 is ignored, and each
    positive order contributes its complex-conjugate negative order. The
    private ``_fft_method`` option selects a static experimental FFT method;
    an optional private phase table supplies reusable geometry.
    """
    _require_x64()
    nside = _validate_nside(nside)
    modes = jnp.asarray(modes)
    if modes.ndim < 2 or modes.shape[-2] != 4 * nside - 1 or modes.shape[-1] < 1:
        raise ValueError("modes must end in (4*nside-1, mmax+1)")
    if not jnp.issubdtype(modes.dtype, jnp.complexfloating):
        raise ValueError("modes must have a complex floating-point dtype")
    if _fft_method not in ("complex", "real"):
        raise ValueError("unknown FFT method")
    if _phase_table is not None:
        _phase_table = _check_phase_table(_phase_table, nside, modes.shape[-1] - 1, modes.real.dtype)
    transform = _modes_to_map_real if _fft_method == "real" else _modes_to_map
    geometry = ring_geometry(nside)
    result = jnp.zeros((*modes.shape[:-2], 12 * nside * nside), dtype=modes.real.dtype)
    for indices, starts, length in _groups(nside):
        ix = jnp.asarray(indices)
        phase = None if _phase_table is None else jnp.conj(
            _group_phase(_phase_table, geometry, indices, starts, nside))
        rings = transform(modes[..., ix, :], geometry.phi0[ix], length, phase=phase)
        if len(starts) == 1:
            result = result.at[..., starts[0]:starts[0] + len(indices) * length].set(
                rings.reshape((*modes.shape[:-2], len(indices) * length)))
        else:
            for i, start in enumerate(starts):
                result = result.at[..., start:start + length].set(rings[..., i, :])
    return result
