"""Face coordinates and RING/NESTED permutations against healpy and DUCC."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_healpix as jhp

hp = pytest.importorskip("healpy")
ducc0 = pytest.importorskip("ducc0")


@pytest.mark.parametrize("nside", [1, 2, 4, 8, 16, 32])
def test_all_pixels(nside):
    """Exhaust face coordinates, both orderings and NESTED centers."""
    pixels = np.arange(12 * nside**2, dtype=np.int64)
    base = ducc0.healpix.Healpix_Base(nside, "RING")
    nested = hp.ring2nest(nside, pixels)
    np.testing.assert_array_equal(jhp.ring2nest(nside, pixels), nested)
    np.testing.assert_array_equal(base.ring2nest(pixels), nested)
    np.testing.assert_array_equal(jhp.nest2ring(nside, nested), pixels)
    for nest in (False, True):
        x, y, face = jhp.pix2xyf(nside, pixels, nest=nest)
        for actual, expected in zip((x, y, face), hp.pix2xyf(nside, pixels, nest=nest)):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(jhp.xyf2pix(nside, x, y, face, nest=nest), pixels)
    theta, phi = hp.pix2ang(nside, pixels, nest=True)
    for actual, expected in zip(jhp.pix2ang(nside, pixels, nest=True), (theta, phi)):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-15)
    np.testing.assert_array_equal(jhp.ang2pix(nside, theta, phi, nest=True), pixels)
    for actual, expected in zip(jhp.pix2vec(nside, pixels, nest=True), hp.pix2vec(nside, pixels, nest=True)):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-15)
    np.testing.assert_array_equal(jhp.vec2pix(nside, *hp.pix2vec(nside, pixels, nest=True), nest=True), pixels)


@pytest.mark.parametrize("nside", [5, 6, 7])
def test_non_power_of_two_faces(nside):
    """RING face coordinates also work without power-of-two NSIDE."""
    pixels = np.arange(12 * nside**2, dtype=np.int64)
    actual = jhp.pix2xyf(nside, pixels)
    for a, b in zip(actual, hp.pix2xyf(nside, pixels)):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(jhp.xyf2pix(nside, *actual), pixels)


def test_large_nested_indices():
    """Check sparse 64-bit indices, including face edges and polar centers."""
    for nside in (2**20, 2**29):
        pixels = np.array([0, 1, nside**2-1, nside**2, 6*nside**2,
                           12*nside**2-2, 12*nside**2-1], dtype=np.int64)
        np.testing.assert_array_equal(jhp.ring2nest(nside, pixels), hp.ring2nest(nside, pixels))
        np.testing.assert_array_equal(jhp.nest2ring(nside, pixels), hp.nest2ring(nside, pixels))
        for actual, expected in zip(jhp.pix2xyf(nside, pixels), hp.pix2xyf(nside, pixels)):
            np.testing.assert_array_equal(actual, expected)


def test_nested_random_and_jit():
    """Check random NESTED directions, compilation and batching."""
    rng = np.random.default_rng(1729)
    theta = np.arccos(rng.uniform(-1, 1, 2000))
    phi = rng.uniform(-6*np.pi, 6*np.pi, 2000)
    expected = hp.ang2pix(16, theta, phi, nest=True)
    np.testing.assert_array_equal(jhp.ang2pix(16, theta, phi, nest=True), expected)
    np.testing.assert_array_equal(jax.jit(lambda t, p: jhp.ang2pix(16, t, p, nest=True))(theta, phi), expected)
    vectors = hp.ang2vec(theta, phi)
    np.testing.assert_array_equal(jhp.vec2pix(16, *vectors.T, nest=True), hp.vec2pix(16, *vectors.T, nest=True))
    pixels = jnp.array([0, 1, 10, 200, 3071], dtype=jnp.int64)
    nested = jax.jit(lambda p: jhp.ring2nest(16, p))(pixels)
    np.testing.assert_array_equal(nested, hp.ring2nest(16, pixels))
    np.testing.assert_array_equal(jax.vmap(lambda p: jhp.nest2ring(16, p))(nested), pixels)


def test_reorder_multi_map():
    """Reordering preserves pixel order, map batches and dtypes under JIT."""
    maps = np.arange(3 * 12 * 4**2, dtype=np.float32).reshape(3, -1)
    for kwargs in ({"r2n": True}, {"n2r": True}, {"inp": "ring", "out": "nested"}):
        expected = hp.reorder(maps, **kwargs)
        actual = jhp.reorder(maps, **kwargs)
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == maps.dtype
        np.testing.assert_array_equal(jax.jit(lambda m: jhp.reorder(m, **kwargs))(maps), expected)
    np.testing.assert_array_equal(jhp.reorder(jhp.reorder(maps, r2n=True), n2r=True), maps)


def test_invalid_face_inputs():
    """Reject invalid nested resolutions, pixels and face coordinates."""
    for fn in (lambda: jhp.ring2nest(5, 0), lambda: jhp.nest2ring(5, 0),
               lambda: jhp.xyf2pix(4, -1, 0, 0), lambda: jhp.xyf2pix(4, 0, 4, 0),
               lambda: jhp.xyf2pix(4, 0, 0, 12), lambda: jhp.pix2xyf(4, 192),
               lambda: jhp.reorder(np.arange(12))):
        with pytest.raises(ValueError):
            fn()
