"""Packed coefficients and scalar spherical harmonic transforms."""

import math
import operator
from numbers import Integral

import jax
import jax.numpy as jnp
import numpy as np

from .pixelfunc import _check_values, _require_x64, _validate_nside, npix2nside


def _half_product(a, b):
    """Compute an even product divided by two without overflowing first."""
    return jnp.where((a & 1) == 0, (a // 2) * b, a * (b // 2))


class Alm:
    """Static methods for healpy's m-major packed alm layout."""

    @staticmethod
    def getidx(lmax, l, m):
        """Return packed indices for degrees ``l`` and nonnegative orders ``m``.

        Array inputs broadcast and can be traced by JAX. The formula follows
        healpy and does not validate the degree or order.
        """
        _require_x64()
        if isinstance(lmax, Integral):
            lmax = int(lmax)
        ell, order = jnp.asarray(l, dtype=jnp.int64), jnp.asarray(m, dtype=jnp.int64)
        return _half_product(order, 2 * lmax + 1 - order) + ell

    @staticmethod
    def getlm(lmax, i=None):
        """Return degree and order for packed indices at a static ``lmax``.

        If ``i`` is omitted, return every mode in the full-M layout. Invalid
        indices are checked eagerly; traced callers must provide valid indices.
        """
        _require_x64()
        if isinstance(lmax, Integral):
            lmax = int(lmax)
        size = Alm.getsize(lmax)
        if size > 2**63 - 1:
            raise ValueError("alm layout exceeds signed 64-bit indexing")
        if i is None:
            i = jnp.arange(size, dtype=jnp.int64)
        i = jnp.asarray(i, dtype=jnp.int64)
        _check_values(i, (i >= 0) & (i < size), "alm index out of range")
        # Near the highest orders of huge layouts, a floating-point
        # discriminant loses integer precision. Search starts exactly there.
        if lmax > 2**24:
            def search(_, bounds):
                low, high = bounds
                mid = (low + high + 1) // 2
                start = _half_product(mid, 2 * lmax + 3 - mid)
                return jnp.where(start <= i, mid, low), jnp.where(start <= i, high, mid - 1)

            low, high = jnp.zeros_like(i), jnp.full_like(i, lmax)
            order, _ = jax.lax.fori_loop(0, (lmax + 1).bit_length(), search, (low, high))
        else:
            # Invert start(m)=m*(2*lmax+3-m)/2 using a stable root.
            b = float(2 * lmax + 3)
            order = jnp.floor(4.0 * i / (b + jnp.sqrt(b * b - 8.0 * i))).astype(jnp.int64)
            start = _half_product(order, 2 * lmax + 3 - order)
            order = jnp.where(start > i, order - 1, order)
            next_start = _half_product(order + 1, 2 * lmax + 2 - order)
            order = jnp.where(next_start <= i, order + 1, order)
        ell = i - _half_product(order, 2 * lmax + 1 - order)
        return ell, order

    @staticmethod
    def getsize(lmax, mmax=None):
        """Return the packed size; out-of-range ``mmax`` defaults to ``lmax``."""
        if isinstance(lmax, Integral):
            lmax = int(lmax)
        if mmax is None or mmax < 0 or mmax > lmax:
            mmax = lmax
        elif isinstance(mmax, Integral):
            mmax = int(mmax)
        return (mmax + 1) * (2 * lmax + 2 - mmax) // 2

    @staticmethod
    def getlmax(s, mmax=None):
        """Return the degree limit implied by a packed size, or -1 if invalid."""
        s = int(s)
        if mmax is not None and mmax >= 0:
            numerator = 2 * s + mmax * mmax - mmax - 2
            denominator = 2 * mmax + 2
            return numerator // denominator if numerator % denominator == 0 else -1
        if s < 0:
            return -1
        root = math.isqrt(1 + 8 * s)
        return (root - 3) // 2 if root * root == 1 + 8 * s and (root - 3) % 2 == 0 else -1


def check_max_nside(nside):
    """Raise if the transform NSIDE exceeds healpy's limit of 8192."""
    if nside > 8192:
        raise ValueError(f"nside {nside} of map cannot be larger than MAX_NSIDE 8192")
    return 0


def resize_alm(alm, lmax, mmax, lmax_out, mmax_out):
    """Return zero-padded or truncated coefficients, preserving shared modes.

    Limits are static and must satisfy 0 <= mmax <= lmax. A two-dimensional
    input returns a list of arrays, matching healpy's component convention.
    JAX arrays are immutable and the input is never modified.
    """
    _require_x64()
    if not (0 <= mmax <= lmax and 0 <= mmax_out <= lmax_out):
        raise ValueError("alm limits must satisfy 0 <= mmax <= lmax")
    alm = jnp.asarray(alm)
    if alm.ndim not in (1, 2):
        raise ValueError("incorrect dimensionality of the input a_lm")
    if alm.shape[-1] != Alm.getsize(lmax, mmax):
        raise ValueError("inconsistent number of input a_lm")
    if alm.ndim == 2:
        return [resize_alm(a, lmax, mmax, lmax_out, mmax_out) for a in alm]
    indices = jnp.arange(Alm.getsize(lmax_out, mmax_out), dtype=jnp.int64)
    ell, order = Alm.getlm(lmax_out, indices)
    shared = (ell <= lmax) & (order <= mmax)
    old_indices = jnp.where(shared, Alm.getidx(lmax, ell, order), 0)
    return jnp.where(shared, alm[old_indices], jnp.zeros((), dtype=alm.dtype))


def _scalar_synthesis(alm, nside, lmax, mmax, *, order_block_size=None,
                      scaling_fast_path=False, phase_table=None):
    """Apply the unweighted scalar synthesis operator to packed alms."""
    from ._latitude import healpix_alm_to_modes
    from ._longitude import modes_to_map

    modes = healpix_alm_to_modes(alm, nside, lmax, mmax,
                                order_block_size=order_block_size,
                                scaling_fast_path=scaling_fast_path)
    return modes_to_map(modes, nside, _phase_table=phase_table)


def _scalar_adjoint(sky, nside, lmax, mmax, *, order_block_size=None,
                    scaling_fast_path=False, phase_table=None):
    """Apply the unweighted packed-real adjoint of scalar synthesis."""
    from ._latitude import healpix_modes_to_alm
    from ._longitude import map_to_modes

    modes = map_to_modes(sky, nside, mmax, _phase_table=phase_table)
    return healpix_modes_to_alm(modes, nside, lmax, mmax,
                                order_block_size=order_block_size,
                                scaling_fast_path=scaling_fast_path)


def _transform_input(values, name, pol):
    """Validate scalar or independent-component inputs at the API boundary."""
    if np.ma.isMaskedArray(values) or (isinstance(values, (tuple, list)) and
                                       any(np.ma.isMaskedArray(v) for v in values)):
        raise NotImplementedError("masked arrays require the later analysis step")
    values = jnp.asarray(values)
    if values.ndim not in (1, 2) or values.shape[-1] == 0:
        raise ValueError(f"{name} must be a nonempty array or stack of arrays")
    if values.ndim == 2 and values.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one component")
    if values.ndim == 2 and values.shape[0] > 1 and pol:
        raise NotImplementedError("polarized transforms are not yet implemented; use pol=False for independent scalars")
    return values


def _synthesis_limits(size, lmax, mmax):
    """Resolve healpy-style synthesis limits against the packed input size."""
    lmax = None if lmax is None else operator.index(lmax)
    mmax = None if mmax is None else operator.index(mmax)
    if mmax is not None and mmax < 0:
        mmax = None
    if lmax is None or lmax < 0:
        # healpy infers a full-order layout here, even when mmax was given.
        lmax = Alm.getlmax(size)
        mmax = lmax
    if mmax is None or mmax > lmax:
        mmax = lmax
    if lmax < 0 or mmax < 0 or mmax > lmax or Alm.getsize(lmax, mmax) != size:
        raise ValueError("wrong alm size or incompatible lmax and mmax")
    return lmax, mmax


def alm2map(alms, nside, lmax=None, mmax=None, pixwin=False, fwhm=0.0,
            sigma=None, pol=True, inplace=False, verbose=True):
    """Synthesize an FP64 RING map from packed scalar spherical harmonics.

    With ``pol=False``, a two-dimensional input is a stack of independent
    scalar alms. Polarization, smoothing and pixel windows are not supported.
    Inputs are never modified. NSIDE and limits must be static under JIT;
    JAX x64 must be enabled. The imaginary part of m=0 is ignored.
    """
    _require_x64()
    nside = _validate_nside(nside)
    check_max_nside(nside)
    if pixwin or fwhm != 0 or (sigma is not None and sigma != 0):
        raise NotImplementedError("pixel windows and smoothing are not yet implemented")
    alm = _transform_input(alms, "alms", pol)
    if alm.ndim == 2 and alm.shape[0] == 1 and pol:
        raise TypeError("a single alm must be passed as a one-dimensional array")
    lmax, mmax = _synthesis_limits(alm.shape[-1], lmax, mmax)
    alm = alm.astype(jnp.complex128)
    if alm.ndim == 1 and nside == 128 and lmax == mmax == 383:
        # Only this full-order CPU workload has repeated composed evidence.
        return jax.lax.platform_dependent(
            alm,
            cpu=lambda a: _scalar_synthesis(a, nside, lmax, mmax,
                                            order_block_size=128, scaling_fast_path=True),
            default=lambda a: _scalar_synthesis(a, nside, lmax, mmax),
        )
    return _scalar_synthesis(alm, nside, lmax, mmax)


def map2alm(maps, lmax=None, mmax=None, iter=3, pol=True, use_weights=False,
            datapath=None, gal_cut=0, use_pixel_weights=False, verbose=True):
    """Analyze unmasked FP64 RING maps with uniform weights and ``iter=0``.

    The healpy default of three iterations is retained but is not implemented,
    so callers must explicitly pass ``iter=0``. With ``pol=False`` a stack is
    treated as independent scalar maps. Masked/UNSEEN pixels, polarization,
    galactic cuts and extra weights are not supported. NSIDE and limits must
    be static under JIT, and JAX x64 must be enabled.
    """
    _require_x64()
    if operator.index(iter) != 0:
        raise NotImplementedError("only uniform map2alm(iter=0) is implemented")
    if use_weights or use_pixel_weights or gal_cut != 0:
        raise NotImplementedError("extra weights and galactic cuts are not yet implemented")
    sky = _transform_input(maps, "maps", pol)
    if jnp.issubdtype(sky.dtype, jnp.complexfloating):
        raise ValueError("maps must contain real values")
    if sky.ndim == 2 and sky.shape[0] == 1:
        sky = sky[0]
    nside = _validate_nside(npix2nside(sky.shape[-1]))
    check_max_nside(nside)
    lmax = 3 * nside - 1 if lmax is None else operator.index(lmax)
    mmax = lmax if mmax is None else operator.index(mmax)
    if lmax < 0 or not 0 <= mmax <= lmax:
        raise ValueError("limits must satisfy 0 <= mmax <= lmax")
    sky = sky.astype(jnp.float64)
    return (4 * math.pi / (12 * nside * nside)) * _scalar_adjoint(sky, nside, lmax, mmax)
