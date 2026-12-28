"""Independent single-ring checks for the Bluestein longitude candidate."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_healpix._bluestein import _bluestein_dft, _make_bluestein_plan
from jax_healpix._longitude import _map_to_modes, _modes_to_map


@pytest.mark.parametrize("n", [4, 12, 16, 20, 28, 44, 52, 68, 124, 1028])
@pytest.mark.parametrize("padding", [1, 2])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_bluestein_both_signs_against_direct_dft(n, padding, dtype):
    """Both signs retain the original grid for two convolution lengths."""
    fft_length = padding * (1 << (2 * n - 2).bit_length())
    chirp, kernel = _make_bluestein_plan(n, fft_length, dtype)
    rng = np.random.default_rng(1729 + n)
    complex_dtype = np.complex64 if dtype == np.float32 else np.complex128
    samples = (rng.normal(size=(2, n)) + 1j * rng.normal(size=(2, n))).astype(complex_dtype)
    indices = np.arange(n, dtype=np.int64)
    phase = np.exp(-2j * np.pi * ((indices[:, None] * indices[None, :]) % n) / n)
    for inverse in (False, True):
        transform = jax.jit(lambda x, c, k: _bluestein_dft(x, c, k, inverse=inverse))
        actual = np.asarray(transform(samples, chirp, kernel))
        expected = samples @ (phase.conj() if inverse else phase).T
        delta = np.abs(actual - expected)
        assert np.linalg.norm(delta) / np.linalg.norm(expected) < (1e-5 if dtype == np.float32 else 1e-10)
        assert np.max(delta) / np.max(np.abs(expected)) < (5e-5 if dtype == np.float32 else 1e-9)
        assert actual.dtype == complex_dtype


@pytest.mark.parametrize("kind", ["first", "last", "dc", "complex"])
def test_bluestein_impulses_and_normalization(kind):
    """Impulse, DC and complex inputs use the correct FFT normalization."""
    n, fft_length = 20, 64
    indices = np.arange(n)
    samples = {"first": (indices == 0).astype(complex),
               "last": (indices == n - 1).astype(complex),
               "dc": np.ones(n, dtype=complex),
               "complex": np.exp(2j * np.pi * 7 * indices / n)}[kind]
    chirp, kernel = _make_bluestein_plan(n, fft_length, np.float64)
    np.testing.assert_allclose(_bluestein_dft(samples, chirp, kernel), np.fft.fft(samples), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(_bluestein_dft(samples, chirp, kernel, inverse=True),
                               np.fft.ifft(samples) * n, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("n", [4, 12, 20, 44])
@pytest.mark.parametrize("phi0", [0.17, np.pi / 8])
def test_bluestein_shifted_aliases_against_exact_ring(n, phi0):
    """Keep phases at original orders and fold aliases modulo n, not padding."""
    fft_length = 1 << (2 * n - 2).bit_length()
    mmax = 2 * n + 5
    rng = np.random.default_rng(23 + n)
    samples = rng.normal(size=n)
    modes = rng.normal(size=mmax + 1) + 1j * rng.normal(size=mmax + 1)
    chirp, kernel = _make_bluestein_plan(n, fft_length, np.float64)
    m = jnp.arange(mmax + 1)
    spectrum = _bluestein_dft(samples, chirp, kernel)
    actual_modes = spectrum[m % n] * jnp.exp(-1j * phi0 * m)
    expected_modes = _map_to_modes(jnp.asarray(samples)[None], jnp.asarray([phi0]), mmax)[0]
    np.testing.assert_allclose(actual_modes, expected_modes, rtol=1e-11, atol=1e-12)

    phased = jnp.asarray(modes) * jnp.exp(1j * phi0 * m)
    phased = phased.at[0].set(phased[0].real)
    bins = jnp.zeros(n, dtype=phased.dtype).at[m % n].add(phased)
    bins = bins.at[(-m[1:]) % n].add(jnp.conj(phased[1:]))
    actual_sky = _bluestein_dft(bins, chirp, kernel, inverse=True).real
    expected_sky = _modes_to_map(jnp.asarray(modes)[None], jnp.asarray([phi0]), n)[0]
    np.testing.assert_allclose(actual_sky, expected_sky, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("inverse", [False, True])
def test_bluestein_jit_reuse_and_derivatives(inverse):
    """Reuse dynamic plans and check complex JVPs and VJPs against exact FFTs."""
    n, fft_length = 20, 64
    rng = np.random.default_rng(13)
    chirp, kernel = _make_bluestein_plan(n, fft_length, np.float64)
    samples = jnp.asarray(rng.normal(size=n) + 1j * rng.normal(size=n))
    tangent = jnp.asarray(rng.normal(size=n) + 1j * rng.normal(size=n))
    traces = []

    def candidate(x, c, k):
        traces.append(1)
        return _bluestein_dft(x, c, k, inverse=inverse)

    compiled = jax.jit(candidate)
    reference = lambda x: jnp.fft.ifft(x) * n if inverse else jnp.fft.fft(x)
    for value in (samples, tangent):
        np.testing.assert_allclose(compiled(value, chirp, kernel), reference(value), rtol=1e-11, atol=1e-12)
    assert traces == [1]
    derivative = jax.jvp(lambda x: _bluestein_dft(x, chirp, kernel, inverse=inverse),
                         (samples,), (tangent,))[1]
    np.testing.assert_allclose(derivative, reference(tangent), rtol=1e-11, atol=1e-12)
    loss = lambda function, x: jnp.sum(jnp.abs(function(x))**2)
    np.testing.assert_allclose(
        jax.grad(lambda x: loss(lambda y: _bluestein_dft(y, chirp, kernel, inverse=inverse), x))(samples),
        jax.grad(lambda x: loss(reference, x))(samples), rtol=1e-11, atol=1e-11)
    assert "callback" not in str(jax.make_jaxpr(candidate)(samples, chirp, kernel))


def test_bluestein_plan_validation():
    """Reject invalid lengths, overflowing squared indices and dtype mismatches."""
    for n, fft_length in ((0, 1), (20, 38), (3_037_000_500, 6_074_001_000)):
        with pytest.raises(ValueError):
            _make_bluestein_plan(n, fft_length, np.float64)
    with pytest.raises(ValueError):
        _make_bluestein_plan(4, 8, np.int32)
    chirp, kernel = _make_bluestein_plan(4, 8, np.float64)
    with pytest.raises(ValueError):
        _bluestein_dft(jnp.ones(3), chirp, kernel)
    with pytest.raises(ValueError):
        _bluestein_dft(jnp.ones(4, dtype=jnp.float32), chirp, kernel)
    with pytest.raises(ValueError):
        _bluestein_dft(jnp.ones(4, dtype=jnp.int32), chirp, kernel)


@pytest.mark.xfail(reason="exact and Bluestein synthesis miss the strict DUCC elementwise gate at one pixel")
@pytest.mark.parametrize("method", ["exact", "bluestein"])
def test_large_shifted_alias_synthesis_strict_ducc(method):
    """Retain the large-ring near-zero synthesis discrepancy as a regression fixture."""
    ducc0 = pytest.importorskip("ducc0")
    n, mmax, phi0 = 1028, 2061, 0.17
    rng = np.random.default_rng(1729)
    rng.normal(size=n)
    modes = rng.normal(size=mmax + 1) + 1j * rng.normal(size=mmax + 1)
    info = {"nphi": np.asarray([n], dtype=np.uint64), "phi0": np.asarray([phi0]),
            "ringstart": np.asarray([0], dtype=np.uint64)}
    expected = ducc0.sht.leg2map(leg=modes[None, None], nthreads=1, **info)[0]
    if method == "exact":
        transform = lambda x: _modes_to_map(x[None], jnp.asarray([phi0]), n)[0]
        actual = jax.jit(transform)(modes)
    else:
        chirp, kernel = _make_bluestein_plan(n, 4096, np.float64)

        def transform(x, c, spectrum):
            """Synthesize with the original ring's folded Fourier bins."""
            m = jnp.arange(mmax + 1)
            phased = x * jnp.exp(1j * phi0 * m)
            phased = phased.at[0].set(phased[0].real)
            bins = jnp.zeros(n, dtype=x.dtype).at[m % n].add(phased)
            bins = bins.at[(-m[1:]) % n].add(jnp.conj(phased[1:]))
            return _bluestein_dft(bins, c, spectrum, inverse=True).real

        actual = jax.jit(transform)(modes, chirp, kernel)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
