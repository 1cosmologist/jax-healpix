"""Packed spherical harmonic coefficient layout and resizing."""

import math
from numbers import Integral

import jax
import jax.numpy as jnp

from .pixelfunc import _check_values, _require_x64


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
