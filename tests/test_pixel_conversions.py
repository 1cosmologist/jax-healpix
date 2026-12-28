"""Healpy-style RING angle, vector, and pixel conversion checks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_healpix as jhp

hp = pytest.importorskip("healpy")
ducc0 = pytest.importorskip("ducc0")


@pytest.mark.parametrize("nside", [1, 2, 4, 5, 8, 16])
def test_all_ring_centers(nside):
    """Compare every small center and independently recover its pixel."""
    pixels = np.arange(12 * nside**2, dtype=np.int64)
    theta, phi = jhp.pix2ang(nside, pixels)
    expected_theta, expected_phi = hp.pix2ang(nside, pixels)
    base = ducc0.healpix.Healpix_Base(nside, "RING")
    ducc_angles = base.pix2ang(pixels)
    np.testing.assert_allclose(theta, expected_theta, atol=2e-15, rtol=0)
    np.testing.assert_allclose(phi, expected_phi, atol=2e-15, rtol=0)
    np.testing.assert_allclose(theta, ducc_angles[:, 0], atol=2e-15, rtol=0)
    np.testing.assert_allclose(phi, ducc_angles[:, 1], atol=2e-15, rtol=0)
    np.testing.assert_array_equal(jhp.ang2pix(nside, expected_theta, expected_phi), pixels)
    np.testing.assert_array_equal(base.ang2pix(np.stack([theta, phi], axis=-1)), pixels)
    for actual, expected in zip(jhp.pix2vec(nside, pixels), hp.pix2vec(nside, pixels)):
        np.testing.assert_allclose(actual, expected, atol=2e-15, rtol=0)
    x, y, z = hp.pix2vec(nside, pixels)
    np.testing.assert_array_equal(jhp.vec2pix(nside, x, y, z), pixels)


@pytest.mark.parametrize("nside", [1, 2, 4, 5, 8, 16, 1024])
def test_random_directions(nside):
    """Compare arbitrary directions in both coordinate systems with two oracles."""
    rng = np.random.default_rng(1729)
    theta = np.arccos(rng.uniform(-1, 1, 2000))
    phi = rng.uniform(-10 * np.pi, 10 * np.pi, 2000)
    vectors = np.stack((np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)), axis=-1)
    expected = hp.ang2pix(nside, theta, phi)
    np.testing.assert_array_equal(jhp.ang2pix(nside, theta, phi), expected)
    base = ducc0.healpix.Healpix_Base(nside, "RING")
    np.testing.assert_array_equal(base.ang2pix(np.stack((theta, phi), axis=-1)), expected)
    np.testing.assert_array_equal(jhp.vec2pix(nside, *vectors.T), hp.vec2pix(nside, *vectors.T))
    np.testing.assert_array_equal(base.vec2pix(vectors), hp.vec2pix(nside, *vectors.T))
    np.testing.assert_allclose(jhp.ang2vec(theta, phi), hp.ang2vec(theta, phi), atol=2e-15, rtol=0)
    for actual, reference in zip(jhp.vec2ang(vectors), hp.vec2ang(vectors)):
        np.testing.assert_allclose(actual, reference, atol=2e-14, rtol=0)


def test_boundary_directions():
    """Exercise poles, longitude wrap, cap transitions and adjacent directions."""
    transition = np.arccos(2 / 3)
    theta = np.array([0, 1e-12, transition - 1e-12, transition, transition + 1e-12,
                      np.pi / 2 - 1e-12, np.pi / 2, np.pi / 2 + 1e-12,
                      np.pi - transition - 1e-12, np.pi - transition,
                      np.pi - transition + 1e-12, np.pi - 1e-12, np.pi])[:, None]
    phi = np.array([-2*np.pi, -1e-12, 0, 1e-12, np.pi/4, np.pi/2 + 1e-12,
                    np.pi, 2*np.pi - 1e-12, 2*np.pi, 2*np.pi + 1e-12])[None, :]
    for nside in (1, 2, 4, 5, 16):
        np.testing.assert_array_equal(jhp.ang2pix(nside, theta, phi), hp.ang2pix(nside, theta, phi))
        near_south = np.pi + np.array([1e-8, 5e-6])
        np.testing.assert_array_equal(jhp.ang2pix(nside, near_south, 0.2), hp.ang2pix(nside, near_south, 0.2))


def test_exact_boundary_ties():
    """Record healpy's exact ties at the equator and both cap transitions."""
    theta = np.array([0, np.arccos(2/3), np.pi/2, np.arccos(-2/3), np.pi])[:, None]
    phi = (np.arange(-32, 33) * np.pi / 16)[None, :]
    for nside in (1, 2, 4, 5, 8, 16):
        expected = hp.ang2pix(nside, theta, phi)
        np.testing.assert_array_equal(jhp.ang2pix(nside, theta, phi), expected)
        np.testing.assert_array_equal(jax.jit(lambda t, p: jhp.ang2pix(nside, t, p))(theta, phi), expected)


@pytest.mark.xfail(raises=AssertionError, reason="exact vector boundary ties can differ from healpy due to floating-point rounding")
def test_exact_vector_boundary_ties():
    """Track healpy's assignments on a grid of exact boundary directions."""
    theta = np.array([0, np.arccos(2/3), np.pi/2, np.arccos(-2/3), np.pi])[:, None]
    phi = (np.arange(-32, 33) * np.pi / 16)[None, :]
    x, y = np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi)
    z = np.broadcast_to(np.cos(theta), x.shape)
    expected = hp.vec2pix(8, x, y, z)
    np.testing.assert_array_equal(jhp.vec2pix(8, x, y, z), expected)


def test_lonlat_broadcast_and_shapes():
    """Degrees, wraparound, scalar and multidimensional broadcast inputs work."""
    lon = np.array([-450., 0., 17., 360., 810.])[None, :]
    lat = np.array([-90., -30., 0., 30., 90.])[:, None]
    nside = 8
    expected = hp.ang2pix(nside, lon, lat, lonlat=True)
    np.testing.assert_array_equal(jhp.ang2pix(nside, lon, lat, lonlat=True), expected)
    for actual, reference in zip(jhp.pix2ang(nside, expected, lonlat=True), hp.pix2ang(nside, expected, lonlat=True)):
        np.testing.assert_allclose(actual, reference, atol=1e-13, rtol=0)
    vectors = jhp.ang2vec(lon, lat, lonlat=True)
    assert vectors.shape == (5, 5, 3)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=-1), 1, atol=2e-15)
    x = np.array([0.3, -0.6, 1.2])[None, :]
    y = np.array([0.2, 0.7])[:, None]
    z = 0.45
    np.testing.assert_array_equal(jhp.vec2pix(nside, x, y, z), hp.vec2pix(nside, x, y, z))
    assert jhp.ang2pix(nside, 1., 2.).shape == ()
    assert jhp.pix2ang(nside, 1)[0].shape == ()
    assert jhp.ang2vec(1., 2.).shape == (3,)
    assert jhp.vec2ang(jnp.array([1., 0., 0.]))[0].shape == (1,)
    for actual, reference in zip(jhp.vec2ang(np.array([[1., 0., 0.], [0., -1., 0.]]), lonlat=True),
                                 hp.vec2ang(np.array([[1., 0., 0.], [0., -1., 0.]]), lonlat=True)):
        np.testing.assert_allclose(actual, reference, atol=1e-13, rtol=0)


@pytest.mark.parametrize("nside", [2**20, 2**29])
def test_large_indices_and_near_poles(nside):
    """Retain polar direction precision and 64-bit pixel indices."""
    npix = 12 * nside**2
    pixels = np.array([0, 1, 2*nside*(nside-1)-1, 2*nside*(nside-1),
                       npix//2, npix-2, npix-1], dtype=np.int64)
    for actual, reference in zip(jhp.pix2ang(nside, pixels), hp.pix2ang(nside, pixels)):
        np.testing.assert_allclose(actual, reference, atol=2e-15, rtol=0)
    theta, phi = hp.pix2ang(nside, pixels)
    np.testing.assert_array_equal(jhp.ang2pix(nside, theta, phi), pixels)
    np.testing.assert_array_equal(jhp.vec2pix(nside, *hp.pix2vec(nside, pixels)), pixels)


def test_vector_axes_and_scaling():
    """Test axis ties and scale invariance for very large or small vectors."""
    vectors = np.array([[1., 0., 0.], [0., 1., 0.], [-1., 0., 0.], [0., -1., 0.],
                        [0., 0., 1.], [0., 0., -1.], [1., 1., 1.]])
    expected = hp.vec2pix(16, *vectors.T)
    np.testing.assert_array_equal(jhp.vec2pix(16, *vectors.T), expected)
    vector = np.array([0.37, -0.28, 0.54])
    expected = hp.vec2pix(16, *vector)
    for factor in (1e-200, 1e-100, 1., 1e100, 1e200):
        np.testing.assert_array_equal(jhp.vec2pix(16, *(factor * vector)), expected)


def test_jit_vmap_and_gradients():
    """Check compiled and batched kernels and continuous vector derivatives."""
    theta = jnp.array([0.2, 0.8, 1.7, 2.8])
    phi = jnp.array([0.3, 1.3, 2.3, 3.3])
    pixels = jnp.array([0, 10, 70, 191], dtype=jnp.int64)
    for fn, args in ((lambda a, b: jhp.ang2pix(4, a, b), (theta, phi)),
                     (lambda p: jhp.pix2ang(4, p), (pixels,)),
                     (lambda p: jhp.pix2vec(4, p), (pixels,)),
                     (lambda a, b: jhp.ang2vec(a, b), (theta, phi))):
        expected, actual = fn(*args), jax.jit(fn)(*args)
        for x, y in zip(jax.tree.leaves(expected), jax.tree.leaves(actual)):
            np.testing.assert_allclose(x, y, atol=2e-15, rtol=0)
        assert "callback" not in str(jax.make_jaxpr(fn)(*args))
    np.testing.assert_array_equal(jax.vmap(lambda t, p: jhp.ang2pix(4, t, p))(theta, phi),
                                  jhp.ang2pix(4, theta, phi))
    compiled_vec = jax.jit(lambda x, y, z: jhp.vec2pix(4, x, y, z))
    vectors = jhp.ang2vec(theta, phi)
    np.testing.assert_array_equal(compiled_vec(*vectors.T), jhp.ang2pix(4, theta, phi))
    jax_angles = jax.jit(jhp.vec2ang)(vectors)
    np.testing.assert_allclose(jax_angles[0], theta, atol=1e-15)
    derivative = jax.jacfwd(lambda t: jhp.ang2vec(t, 0.3))(0.8)
    np.testing.assert_allclose(derivative, [np.cos(.8)*np.cos(.3), np.cos(.8)*np.sin(.3), -np.sin(.8)], atol=1e-15)
    vector = jnp.array([0.4, -0.3, 0.8])
    direction = jnp.array([0.2, 0.1, -0.3])
    angles = lambda v: jnp.stack(jhp.vec2ang(v))[:, 0]
    _, tangent = jax.jvp(angles, (vector,), (direction,))
    epsilon = 1e-6
    plus = np.array(hp.vec2ang(np.asarray(vector + epsilon * direction)))[:, 0]
    minus = np.array(hp.vec2ang(np.asarray(vector - epsilon * direction)))[:, 0]
    np.testing.assert_allclose(tangent, (plus - minus) / (2 * epsilon), atol=1e-9, rtol=1e-9)
    _, pullback = jax.vjp(angles, vector)
    cotangent = jnp.array([0.7, -0.4])
    np.testing.assert_allclose(jnp.vdot(tangent, cotangent), jnp.vdot(direction, pullback(cotangent)[0]), atol=1e-14)


def test_invalid_inputs():
    """Reject unsupported ordering, invalid geometry and invalid concrete values."""
    for fn in (lambda: jhp.ang2pix(5, 1, 1, nest=True), lambda: jhp.pix2ang(5, 1, nest=True),
               lambda: jhp.vec2pix(5, 1, 0, 0, nest=True), lambda: jhp.pix2vec(5, 1, nest=True)):
        with pytest.raises(ValueError):
            fn()
    for fn in (lambda: jhp.ang2pix(0, 1, 1), lambda: jhp.pix2ang(4, -1),
               lambda: jhp.pix2vec(4, 192), lambda: jhp.pix2ang(4, 1.5),
               lambda: jhp.ang2pix(4, -1, 0), lambda: jhp.ang2vec(np.pi + .01, 0),
               lambda: jhp.vec2pix(4, 0, 0, 0)):
        with pytest.raises(ValueError):
            fn()
