"""Healpy-style checks for size helpers and JAX RING geometry."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_healpix as jhp
from jax_healpix.pixelfunc import ring_geometry

hp = pytest.importorskip("healpy")
ducc0 = pytest.importorskip("ducc0")


@pytest.mark.parametrize("nside", [1, 2, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256, 512])
def test_geometry_and_pix2ring(nside):
    """Compare every descriptor with both reference libraries and pixel rings."""
    rings = np.arange(1, 4 * nside, dtype=np.int64)
    plan = ring_geometry(nside)
    info = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
    np.testing.assert_array_equal(plan.start, info["ringstart"])
    np.testing.assert_array_equal(plan.length, info["nphi"])
    np.testing.assert_allclose(plan.theta, info["theta"], atol=1e-15)
    np.testing.assert_allclose(plan.phi0, info["phi0"], atol=1e-15)
    np.testing.assert_allclose(plan.sintheta, np.sin(info["theta"]), atol=1e-15)
    np.testing.assert_allclose(plan.costheta, np.cos(info["theta"]), atol=1e-15)
    np.testing.assert_array_equal(plan.start[1:], plan.start[:-1] + plan.length[:-1])
    np.testing.assert_array_equal(plan.length, plan.length[::-1])
    assert int(plan.length.sum()) == 12 * nside**2
    # healpy ringinfo aborts for some non-power-of-two NSIDE; use DUCC there.
    if nside & (nside - 1) == 0:
        for actual, expected in zip(jhp.ringinfo(nside, rings), hp.ringinfo(nside, rings)):
            np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-15)
    pixels = np.arange(12 * nside**2, dtype=np.int64)
    np.testing.assert_array_equal(jhp.pix2ring(nside, pixels), np.repeat(rings, info["nphi"].astype(np.int64)))
    np.testing.assert_array_equal(jhp.pix2ring(nside, pixels), hp.pix2ring(nside, pixels))
    if nside & (nside - 1) == 0:
        np.testing.assert_array_equal(jhp.pix2ring(nside, pixels, nest=True), hp.pix2ring(nside, pixels, nest=True))


def test_jit_geometry():
    """Ring and pixel kernels trace, batch, and match eager results."""
    rings = jnp.array([1, 4, 8, 15], dtype=jnp.int64)
    pixels = jnp.array([0, 1, 50, 191], dtype=jnp.int64)
    for got, expected in zip(jax.jit(lambda x: jhp.ringinfo(4, x))(rings), jhp.ringinfo(4, rings)):
        np.testing.assert_array_equal(got, expected)
    # Input conversion happens inside the compiled kernel, retaining wide
    # output indices for narrow and unsigned input dtypes.
    for dtype in (np.int32, np.uint64):
        input_rings = np.array([1, 4, 8, 15], dtype=dtype)
        for actual, expected in zip(jax.jit(lambda r: jhp.ringinfo(4, r))(input_rings), jhp.ringinfo(4, rings)):
            np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-15)
            assert np.asarray(actual).dtype == np.asarray(expected).dtype
    # Traced arrays, batched rings and sequences containing tracers must not
    # be copied to the host for eager validation.
    batched_rings = jnp.stack([rings, rings[::-1]])
    batched = jax.jit(jax.vmap(lambda r: jhp.ringinfo(4, r)))(batched_rings)
    for field, expected in zip(batched, jhp.ringinfo(4, rings)):
        np.testing.assert_allclose(field[0], expected, rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(field[1], expected[::-1], rtol=1e-14, atol=1e-15)
    traced_list = jax.jit(lambda r: jhp.ringinfo(4, [r, 8]))(jnp.int64(4))
    for actual, expected in zip(traced_list, jhp.ringinfo(4, np.array([4, 8]))):
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-15)
    for actual, expected in zip(jax.jit(lambda: ring_geometry(4))(), ring_geometry(4)):
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-15)
    assert "callback" not in str(jax.make_jaxpr(lambda r: jhp.ringinfo(4, r))(rings))
    for nest in [False, True]:
        actual = jax.jit(lambda x: jhp.pix2ring(4, x, nest=nest))(pixels)
        np.testing.assert_array_equal(actual, jhp.pix2ring(4, pixels, nest=nest))
        batched = jax.vmap(lambda x: jhp.pix2ring(4, x, nest=nest))(jnp.stack([pixels, pixels]))
        np.testing.assert_array_equal(batched, np.stack([actual, actual]))


def test_large_metadata():
    """Exercise 64-bit boundaries without allocating a map or full ring plan."""
    nside = 2**20
    pixels = np.array([0, 2*nside*(nside-1)-1, 2*nside*(nside-1), 6*nside*nside, 12*nside*nside-1], dtype=np.int64)
    np.testing.assert_array_equal(jhp.pix2ring(nside, pixels), hp.pix2ring(nside, pixels))
    rings = np.array([1, nside, 2*nside, 3*nside, 4*nside-1], dtype=np.int64)
    for actual, expected in zip(jhp.ringinfo(nside, rings), hp.ringinfo(nside, rings)):
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-15)


def test_size_and_order_helpers():
    """Check RING versus NESTED validity and healpy's unusual size cases."""
    nsides = np.array([-1, 0, 1, 2, 4, 5, 6, 7, 8, 2**29, 2**30])
    for nest in (False, True):
        np.testing.assert_array_equal(jhp.isnsideok(nsides, nest), hp.isnsideok(nsides, nest))
    for nside in [0, 1, 2, 4, 5, 6, 8, 2**20]:
        size = hp.nside2npix(nside)
        assert jhp.nside2npix(nside) == size
        assert jhp.isnpixok(size) == hp.isnpixok(size)
        assert jhp.npix2nside(size) == hp.npix2nside(size)
    assert jhp.nside2npix(-2) == hp.nside2npix(-2)
    np.testing.assert_array_equal(jhp.nside2npix(np.array([2**20], dtype=np.int32)), [12 * 2**40])
    assert jhp.nside2npix(np.int32(2**20)) == 12 * 2**40
    assert not jhp.isnpixok(13)
    # Floating-point square roots alone can misclassify nearby 64-bit sizes.
    large = 12 * (2**29)**2
    np.testing.assert_array_equal(jhp.isnpixok(np.array([large, large + 1], dtype=np.int64)), [True, False])
    assert not jhp.isnpixok(large + 1)
    with pytest.raises(ValueError):
        jhp.npix2nside(large + 1)
    for order in range(20):
        assert jhp.order2nside(order) == hp.order2nside(order)
        assert jhp.order2npix(order) == hp.order2npix(order)
        assert jhp.nside2order(2**order) == hp.nside2order(2**order)
        assert jhp.npix2order(12 * 4**order) == hp.npix2order(12 * 4**order)
    np.testing.assert_array_equal(jhp.order2nside(np.arange(8)), hp.order2nside(np.arange(8)))
    for npix in (4, 12, 13, 355, 768, 769, 12 * 2**40):
        assert jhp.pixelfunc.get_min_valid_nside(npix) == hp.pixelfunc.get_min_valid_nside(npix)
    for fn, arg in [(jhp.npix2nside, 13), (jhp.nside2order, 0), (jhp.nside2order, 5), (jhp.order2nside, 30)]:
        with pytest.raises(ValueError):
            fn(arg)
    assert jhp.check_max_nside(8192) == 0
    with pytest.raises(ValueError):
        jhp.check_max_nside(8193)


def test_invalid_geometry_inputs():
    """Bad static geometry and concrete indices fail before tracing."""
    for nside in (0, -1, 2**30):
        with pytest.raises(ValueError):
            jhp.ringinfo(nside, np.array([1]))
    with pytest.raises(ValueError):
        jhp.pix2ring(5, np.array([0]), nest=True)
    for ring in (0, 8):
        with pytest.raises(ValueError):
            jhp.ringinfo(2, np.array([ring]))
    for ring in (np.array([0]), jnp.array([8]), np.array([1.0]), np.array([[1]])):
        with pytest.raises(ValueError):
            jhp.ringinfo(2, ring)
    for pix in (-1, 48):
        with pytest.raises(ValueError):
            jhp.pix2ring(2, np.array([pix]))
