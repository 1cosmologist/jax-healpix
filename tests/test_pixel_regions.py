"""Pixel boundaries, interpolation and neighborhoods against healpy."""

import jax
import numpy as np
import pytest

import jax_healpix as jhp

hp = pytest.importorskip("healpy")
ducc0 = pytest.importorskip("ducc0")


@pytest.mark.parametrize("nside", [1, 2, 4, 5, 8])
@pytest.mark.parametrize("step", [1, 3])
def test_boundaries(nside, step):
    """Compare corners and intermediate edge samples for all small pixels."""
    pixels = np.arange(12 * nside**2)
    for nest in ([False, True] if nside & (nside - 1) == 0 else [False]):
        actual = jhp.boundaries(nside, pixels, step=step, nest=nest)
        expected = hp.boundaries(nside, pixels, step=step, nest=nest)
        np.testing.assert_allclose(actual, expected, atol=3e-15, rtol=0)
        np.testing.assert_allclose(np.linalg.norm(actual, axis=-2), 1., atol=3e-15)


def test_boundaries_jit():
    """Boundary vectors retain scalar shape and compile without callbacks."""
    expected = hp.boundaries(4, 9, step=2)
    actual = jax.jit(lambda p: jhp.boundaries(4, p, step=2))(9)
    assert actual.shape == (3, 8)
    np.testing.assert_allclose(actual, expected, atol=2e-15, rtol=0)
    with pytest.raises(ValueError):
        jhp.boundaries(4, 0, step=0)


@pytest.mark.parametrize("nside", [1, 2, 4, 5, 8])
def test_interpolation(nside):
    """Check random, seam and polar weights and multi-map interpolation."""
    rng = np.random.default_rng(1729)
    theta = np.concatenate(([0., .001, np.pi-.001, np.pi], np.arccos(rng.uniform(-1, 1, 500))))
    phi = np.concatenate(([0., .5, .5, 0.], rng.uniform(-6*np.pi, 6*np.pi, 500)))
    for nest in ([False, True] if nside & (nside - 1) == 0 else [False]):
        actual_p, actual_w = jhp.get_interp_weights(nside, theta, phi, nest=nest)
        expected_p, expected_w = hp.get_interp_weights(nside, theta, phi, nest=nest)
        np.testing.assert_array_equal(actual_p, expected_p)
        np.testing.assert_allclose(actual_w, expected_w, atol=2e-13, rtol=0)
        np.testing.assert_allclose(np.sum(actual_w, axis=0), 1., atol=2e-15)
        maps = rng.normal(size=(2, 12 * nside**2))
        np.testing.assert_allclose(jhp.get_interp_val(maps, theta, phi, nest=nest),
                                   hp.get_interp_val(maps, theta, phi, nest=nest), atol=3e-13, rtol=0)
        np.testing.assert_allclose(jhp.get_interp_val(np.ones(12*nside**2), theta, phi, nest=nest), 1., atol=2e-15)


def test_interpolation_centers_and_gradients():
    """Check pixel-center values and derivatives away from ring boundaries."""
    pixels = np.arange(12 * 4**2)
    sky = np.arange(len(pixels), dtype=float)
    theta, phi = hp.pix2ang(4, pixels)
    np.testing.assert_allclose(jhp.get_interp_val(sky, theta, phi), sky, atol=1e-12, rtol=0)
    theta, phi = 1.1, 1.23
    fn = lambda t: jhp.get_interp_val(sky, t, phi)
    expected = (hp.get_interp_val(sky, theta+1e-6, phi) - hp.get_interp_val(sky, theta-1e-6, phi)) / 2e-6
    np.testing.assert_allclose(jax.grad(fn)(theta), expected, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(jax.jit(fn)(theta), hp.get_interp_val(sky, theta, phi), atol=1e-12)


def test_geometry_lonlat_and_broadcast():
    """Broadcast degrees for interpolation and angle-based neighbors."""
    lon = np.array([13., 71., 199.])[None, :]
    lat = np.array([-66., -19., 31., 72.])[:, None]
    for nest in (False, True):
        pixels, weights = jhp.get_interp_weights(8, lon, lat, nest=nest, lonlat=True)
        expected_pixels, expected_weights = hp.get_interp_weights(8, lon, lat, nest=nest, lonlat=True)
        np.testing.assert_array_equal(pixels, expected_pixels)
        np.testing.assert_allclose(weights, expected_weights, atol=2e-14, rtol=0)
        np.testing.assert_array_equal(jhp.get_all_neighbours(8, lon, lat, nest=nest, lonlat=True),
                                      hp.get_all_neighbours(8, lon, lat, nest=nest, lonlat=True))
    pixels = np.arange(192)
    neighbors, weights = jhp.get_interp_weights(4, pixels)
    np.testing.assert_allclose(np.sum(np.asarray(neighbors) * np.asarray(weights), axis=0), pixels, atol=1e-12)


@pytest.mark.xfail(raises=AssertionError, reason="pixel-center interpolation ties can choose different zero-weight neighbors")
def test_interpolation_center_neighbor_ties():
    """Track healpy's index ordering at centers lying exactly on ring ties."""
    pixels = np.arange(12 * 4**2)
    actual, _ = jhp.get_interp_weights(4, pixels)
    expected, _ = hp.get_interp_weights(4, pixels)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("nside", [1, 2, 4, 5, 8, 16])
def test_neighbors(nside):
    """Exhaust small pixels, including face seams and missing neighbors."""
    pixels = np.arange(12 * nside**2, dtype=np.int64)
    base = ducc0.healpix.Healpix_Base(nside, "RING")
    for nest in ([False, True] if nside & (nside - 1) == 0 else [False]):
        actual = jhp.get_all_neighbours(nside, pixels, nest=nest)
        expected = hp.get_all_neighbours(nside, pixels, nest=nest)
        np.testing.assert_array_equal(actual, expected)
        if not nest:
            np.testing.assert_array_equal(np.asarray(actual).T, base.neighbors(pixels))


def test_neighbors_large_and_jit():
    """Exercise high-resolution face edges and compiled fixed-shape results."""
    rng = np.random.default_rng(1729)
    for nside in (2**20, 2**29, 2**29-1):
        edge = rng.integers(0, nside, 64, dtype=np.int64)
        face = rng.integers(0, 12, 64, dtype=np.int64)
        pixels = np.concatenate([np.asarray(jhp.xyf2pix(nside, np.full_like(edge, v), edge, face))
                                 for v in (0, 1, nside-2, nside-1)] +
                                [np.asarray(jhp.xyf2pix(nside, edge, np.full_like(edge, v), face))
                                 for v in (0, 1, nside-2, nside-1)] +
                                [np.array([0, 1, 12*nside*nside-2, 12*nside*nside-1])])
        np.testing.assert_array_equal(jhp.get_all_neighbours(nside, pixels), hp.get_all_neighbours(nside, pixels))
    pixels = np.array([0, 7, 18, 191])
    np.testing.assert_array_equal(jax.jit(lambda p: jhp.get_all_neighbours(4, p))(pixels), hp.get_all_neighbours(4, pixels))


@pytest.mark.parametrize("nside", [1, 2, 4, 5, 8, 16, 256, 2**20])
def test_max_pixrad(nside):
    """Check the maximum center-to-corner angle in radians and degrees."""
    np.testing.assert_allclose(jhp.max_pixrad(nside), hp.max_pixrad(nside), atol=3e-16, rtol=1e-10)
    np.testing.assert_allclose(jhp.max_pixrad(nside, degrees=True), hp.max_pixrad(nside, degrees=True), atol=2e-14, rtol=1e-10)
