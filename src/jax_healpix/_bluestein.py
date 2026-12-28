"""Internal single-ring Bluestein transform for longitude experiments.

The plan stores a chirp and the FFT of its convolution kernel. Transform
signs are unnormalized in both directions, matching longitude's exact DFT.
"""

import math
import operator

import jax.numpy as jnp

from .pixelfunc import _require_x64


def _make_bluestein_plan(n, fft_length, dtype):
    """Prepare the chirp and convolution spectrum for a static ring length.

    ``fft_length`` must be at least ``2*n-1``. Squared indices are reduced
    modulo ``2*n`` in int64 before conversion to the requested real dtype.
    """
    _require_x64()
    n, fft_length = operator.index(n), operator.index(fft_length)
    dtype = jnp.dtype(dtype)
    if n < 1 or n > math.isqrt((1 << 63) - 1) or fft_length < 2 * n - 1:
        raise ValueError("invalid ring or convolution length")
    if dtype not in (jnp.dtype("float32"), jnp.dtype("float64")):
        raise ValueError("dtype must be float32 or float64")
    indices = jnp.arange(n, dtype=jnp.int64)
    square_mod = (indices * indices) % (2 * n)
    angle = square_mod.astype(dtype) * jnp.asarray(jnp.pi / n, dtype=dtype)
    chirp = jnp.exp(-1j * angle)
    kernel = jnp.zeros(fft_length, dtype=chirp.dtype)
    kernel = kernel.at[:n].set(jnp.conj(chirp))
    kernel = kernel.at[fft_length - indices[1:]].set(jnp.conj(chirp[1:]))
    return chirp, jnp.fft.fft(kernel)


def _bluestein_dft(samples, chirp, kernel_spectrum, *, inverse=False):
    """Apply the unnormalized forward or inverse DFT along the last axis.

    The plan arrays are dynamic arguments and can be reused for changed input
    or leading batches. ``inverse`` is static when the function is compiled.
    """
    _require_x64()
    samples, chirp, kernel_spectrum = map(jnp.asarray, (samples, chirp, kernel_spectrum))
    if samples.ndim < 1 or chirp.ndim != 1 or kernel_spectrum.ndim != 1:
        raise ValueError("samples and plan arrays have invalid dimensions")
    n, fft_length = chirp.shape[0], kernel_spectrum.shape[0]
    if n < 1 or samples.shape[-1] != n or fft_length < 2 * n - 1:
        raise ValueError("plan lengths do not match the input ring")
    if not jnp.issubdtype(samples.dtype, jnp.inexact):
        raise ValueError("samples must be real or complex floating point")
    if chirp.dtype != jnp.result_type(samples.dtype, jnp.complex64) or kernel_spectrum.dtype != chirp.dtype:
        raise ValueError("plan dtype does not match the input precision")
    if inverse:
        samples = jnp.conj(samples)
    padded = jnp.pad(samples * chirp, [(0, 0)] * (samples.ndim - 1) + [(0, fft_length - n)])
    convolution = jnp.fft.ifft(jnp.fft.fft(padded, axis=-1) * kernel_spectrum, axis=-1)
    result = convolution[..., :n] * chirp
    return jnp.conj(result) if inverse else result
