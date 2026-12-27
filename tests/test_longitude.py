"""Independent tests of the unweighted RING longitude operators."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_healpix._longitude import _map_to_modes, _modes_to_map, map_to_modes, modes_to_map

ducc0 = pytest.importorskip("ducc0")


def geometry(nside):
    """Return independent reference descriptors in north-to-south order."""
    return ducc0.healpix.Healpix_Base(nside, "RING").sht_info()


def direct_forward(sky, info, mmax):
    """Evaluate each nonnegative Fourier order by its defining sum."""
    result = []
    for start, length, phi0 in zip(info["ringstart"], info["nphi"], info["phi0"]):
        start, length = int(start), int(length)
        phi = phi0 + 2 * np.pi * np.arange(length) / length
        result.append(np.sum(sky[start:start + length, None] *
                             np.exp(-1j * phi[:, None] * np.arange(mmax + 1)), axis=0))
    return np.asarray(result)


def direct_reverse(modes, info):
    """Evaluate a real field by summing the signed Fourier modes."""
    rings = []
    m = np.arange(modes.shape[-1])
    for coeff, length, phi0 in zip(modes, info["nphi"], info["phi0"]):
        phi = phi0 + 2 * np.pi * np.arange(int(length)) / int(length)
        terms = coeff[None, :] * np.exp(1j * phi[:, None] * m)
        rings.append(terms[:, 0].real + 2 * terms[:, 1:].real.sum(axis=1))
    return np.concatenate(rings)


@pytest.mark.parametrize("nside", [1, 2, 4, 5, 8])
@pytest.mark.parametrize("order", ["zero", "low", "aliased"])
def test_directions_against_direct_and_ducc(nside, order):
    """Each direction agrees with two independent references, including aliases."""
    mmax = {"zero": 0, "low": nside, "aliased": 4 * nside + 5}[order]
    info = geometry(nside)
    rng = np.random.default_rng(1729 + nside + mmax)
    sky = rng.normal(size=12 * nside**2)
    modes = rng.normal(size=(4 * nside - 1, mmax + 1)) + 1j * rng.normal(size=(4 * nside - 1, mmax + 1))
    kwargs = {key: info[key] for key in ("nphi", "phi0", "ringstart")}
    forward = map_to_modes(sky, nside, mmax)
    reverse = modes_to_map(modes, nside)
    np.testing.assert_allclose(forward, direct_forward(sky, info, mmax), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(forward, ducc0.sht.map2leg(map=sky[None], mmax=mmax, **kwargs)[0], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(reverse, direct_reverse(modes, info), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(reverse, ducc0.sht.leg2map(leg=modes[None], **kwargs)[0], rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("kind", ["first", "last", "dc", "alternating", "sine", "cosine"])
@pytest.mark.parametrize("phi0", [0.0, 0.17, np.pi / 8])
def test_equal_length_ring_patterns(kind, phi0):
    """Exercise DC, Nyquist, impulses, shifts, and frequencies above Nyquist."""
    nphi, mmax = 8, 19
    j = np.arange(nphi)
    samples = {
        "first": (j == 0).astype(float), "last": (j == nphi - 1).astype(float),
        "dc": np.ones(nphi), "alternating": (-1.0)**j,
        "sine": np.sin(2 * np.pi * j / nphi), "cosine": np.cos(2 * np.pi * j / nphi),
    }[kind]
    phi = phi0 + 2 * np.pi * j / nphi
    expected = np.exp(-1j * phi[:, None] * np.arange(mmax + 1)).T @ samples
    np.testing.assert_allclose(_map_to_modes(jnp.asarray(samples)[None], jnp.array([phi0]), mmax)[0], expected, atol=1e-12)


@pytest.mark.parametrize("phi0", [0.0, 0.17, np.pi / 8])
def test_ring_alias_collisions(phi0):
    """Accumulate distinct signed orders with different phases in shared bins."""
    nphi, mmax = 8, 19
    phi = phi0 + 2 * np.pi * np.arange(nphi) / nphi
    coeff = np.zeros(mmax + 1, dtype=complex)
    coeff[[0, 4, 8, 12, 16, 19]] = [1 + 2j, 2 - 1j, -3 + 0.3j, 0.1 - 0.7j, 0.4 + 2j, 0.5 + 0.9j]
    expected_map = coeff[0].real + 2 * (np.exp(1j * phi[:, None] * np.arange(1, mmax + 1)) @ coeff[1:]).real
    np.testing.assert_allclose(_modes_to_map(jnp.asarray(coeff)[None], jnp.array([phi0]), nphi)[0], expected_map, atol=1e-12)


def test_jit_batches_and_adjoint():
    """Compiled and vectorized operators obey the packed-real adjoint identity."""
    nside, mmax = 4, 19
    rng = np.random.default_rng(932)
    sky = rng.normal(size=(2, 12 * nside**2))
    modes = rng.normal(size=(2, 4 * nside - 1, mmax + 1)) + 1j * rng.normal(size=(2, 4 * nside - 1, mmax + 1))
    forward = jax.jit(lambda x: map_to_modes(x, nside, mmax))(sky)
    reverse = jax.jit(lambda x: modes_to_map(x, nside))(modes)
    np.testing.assert_allclose(forward, jax.vmap(lambda x: map_to_modes(x, nside, mmax))(sky), atol=1e-12)
    np.testing.assert_allclose(reverse, jax.vmap(lambda x: modes_to_map(x, nside))(modes), atol=1e-12)
    for i in range(2):
        lhs = np.vdot(sky[i], reverse[i]).real
        weighted = np.ones(mmax + 1)
        weighted[1:] = 2
        rhs = np.sum(weighted * (np.conj(modes[i]) * forward[i]).real)
        np.testing.assert_allclose(lhs, rhs, rtol=1e-11, atol=1e-11)
    assert "callback" not in str(jax.make_jaxpr(lambda x: map_to_modes(x, nside, mmax))(sky))
    assert "callback" not in str(jax.make_jaxpr(lambda x: modes_to_map(x, nside))(modes))


def test_shapes_and_dtypes():
    """Reject malformed internal inputs and retain the input's precision."""
    with pytest.raises(ValueError):
        map_to_modes(np.ones(11), 1, 1)
    with pytest.raises(ValueError):
        map_to_modes(np.ones(12), 1, -1)
    with pytest.raises(ValueError):
        map_to_modes(np.ones(12, dtype=int), 1, 1)
    with pytest.raises(ValueError):
        modes_to_map(np.ones((3, 1)), 1)
    with pytest.raises(ValueError):
        modes_to_map(np.ones((2, 1), dtype=complex), 1)
    assert map_to_modes(np.ones(12, dtype=np.float32), 1, 2).dtype == jnp.complex64
    assert modes_to_map(np.ones((3, 3), dtype=np.complex64), 1).dtype == jnp.float32


def test_fp32_against_ducc():
    """Qualify reduced-precision stage outputs separately from FP64."""
    nside, mmax = 4, 11
    rng = np.random.default_rng(71)
    sky = rng.normal(size=12 * nside**2).astype(np.float32)
    modes = (rng.normal(size=(4 * nside - 1, mmax + 1)) +
             1j * rng.normal(size=(4 * nside - 1, mmax + 1))).astype(np.complex64)
    info = geometry(nside)
    kwargs = {key: info[key] for key in ("nphi", "phi0", "ringstart")}
    expected_modes = ducc0.sht.map2leg(map=sky[None], mmax=mmax, **kwargs)[0]
    expected_sky = ducc0.sht.leg2map(leg=modes[None], **kwargs)[0]
    for actual, expected in ((map_to_modes(sky, nside, mmax), expected_modes),
                             (modes_to_map(modes, nside), expected_sky)):
        relative_l2 = np.linalg.norm(np.asarray(actual) - expected) / np.linalg.norm(expected)
        assert relative_l2 < 1e-5


def test_directional_derivatives():
    """Check JVPs and reverse-mode gradients against independent differences."""
    nside, mmax = 2, 7
    rng = np.random.default_rng(19)
    sky = jnp.asarray(rng.normal(size=12 * nside**2))
    direction = jnp.asarray(rng.normal(size=sky.shape))
    modes = jnp.asarray(rng.normal(size=(4 * nside - 1, mmax + 1)) +
                        1j * rng.normal(size=(4 * nside - 1, mmax + 1)))
    mode_direction = jnp.asarray(rng.normal(size=modes.shape) + 1j * rng.normal(size=modes.shape))
    forward = lambda x: map_to_modes(x, nside, mmax)
    reverse = lambda x: modes_to_map(x, nside)
    _, tangent = jax.jvp(forward, (sky,), (direction,))
    np.testing.assert_allclose(tangent, forward(direction), atol=1e-12)
    _, tangent = jax.jvp(reverse, (modes,), (mode_direction,))
    np.testing.assert_allclose(tangent, reverse(mode_direction), atol=1e-12)
    for function, x, delta in ((lambda v: jnp.sum(jnp.abs(forward(v))**2), sky, direction),
                               (lambda v: jnp.sum(reverse(v)**2), modes, mode_direction)):
        eps = 1e-5
        difference = (function(x + eps * delta) - function(x - eps * delta)) / (2 * eps)
        # JAX's complex gradient uses the real part of grad * tangent.
        derivative = jnp.real(jnp.sum(jax.grad(function)(x) * delta))
        np.testing.assert_allclose(derivative, difference, rtol=1e-8, atol=1e-8)
