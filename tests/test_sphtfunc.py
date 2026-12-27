"""Healpy-style checks for coefficient indexing and resizing."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_healpix as jhp

hp = pytest.importorskip("healpy")


@pytest.mark.parametrize("lmax", [0, 1, 2, 5, 16])
def test_getlm_and_getidx(lmax):
    """Exhaust every mode and truncated order, checking both directions."""
    ell, order = jhp.Alm.getlm(lmax)
    expected = hp.Alm.getlm(lmax)
    np.testing.assert_array_equal(ell, expected[0])
    np.testing.assert_array_equal(order, expected[1])
    np.testing.assert_array_equal(jhp.Alm.getidx(lmax, ell, order), np.arange(len(ell)))
    for mmax in range(lmax + 1):
        size = jhp.Alm.getsize(lmax, mmax)
        assert size == hp.Alm.getsize(lmax, mmax)
        assert jhp.Alm.getlmax(size, mmax) == hp.Alm.getlmax(size, mmax)
        np.testing.assert_array_equal(order[:size] <= mmax, True)


def test_getlm_overflow():
    """Invert mode indices above 32 bits, including order boundaries."""
    lmax = 100_000
    assert jhp.Alm.getsize(np.int32(lmax)) == hp.Alm.getsize(lmax)
    ell = np.array([0, lmax, 80_000, 90_000, lmax, lmax], dtype=np.int64)
    order = np.array([0, 0, 80_000, 80_000, 99_999, 100_000], dtype=np.int64)
    expected = hp.Alm.getidx(lmax, ell, order)
    assert max(expected) > 2**32
    np.testing.assert_array_equal(jhp.Alm.getidx(lmax, ell, order), expected)
    actual = jhp.Alm.getlm(lmax, expected)
    np.testing.assert_array_equal(actual[0], ell)
    np.testing.assert_array_equal(actual[1], order)
    # At very large L the floating-point inverse loses precision near m=L.
    lmax = 4_000_000_000
    orders = np.array([0, lmax // 2, lmax - 100, lmax - 10, lmax - 2, lmax - 1, lmax], dtype=np.int64)
    indices = np.array([int(m) * (2*lmax + 3 - int(m)) // 2 for m in orders], dtype=np.int64)
    degrees, recovered = jax.jit(lambda i: jhp.Alm.getlm(lmax, i))(indices)
    np.testing.assert_array_equal(recovered, orders)
    np.testing.assert_array_equal(degrees, orders)
    with pytest.raises(ValueError):
        jhp.Alm.getlm(3, 10)
    with pytest.raises(ValueError):
        jhp.Alm.getlm(5_000_000_000, np.array([0]))


def test_alm_helpers_and_jit():
    """Match default M behavior and compile/batch vector indexing."""
    for m in (None, -2, 0, 2, 3, 4):
        assert jhp.Alm.getsize(3, m) == hp.Alm.getsize(3, m)
    for size in range(20):
        for m in (None, -1, 0, 1, 3):
            assert jhp.Alm.getlmax(size, m) == hp.Alm.getlmax(size, m)
    indexes = jnp.array([0, 4, 5, 14], dtype=jnp.int64)
    ell, order = jax.jit(lambda i: jhp.Alm.getlm(4, i))(indexes)
    np.testing.assert_array_equal(jax.jit(lambda l, m: jhp.Alm.getidx(4, l, m))(ell, order), indexes)
    batch = jax.vmap(lambda i: jhp.Alm.getlm(4, i))(jnp.stack([indexes, indexes]))
    np.testing.assert_array_equal(batch[0], np.stack([ell, ell]))


@pytest.mark.parametrize("limits", [(5, 3, 3, 2), (3, 2, 7, 5), (4, 0, 2, 2), (2, 2, 4, 0), (0, 0, 0, 0)])
def test_resize_alm(limits):
    """Check shrinking, padding, components, JIT and input preservation."""
    lmax, mmax, lout, mout = limits
    original = np.arange(hp.Alm.getsize(lmax, mmax), dtype=np.float64).astype(complex) * (1+1j)
    before = original.copy()
    expected = hp.resize_alm(original, lmax, mmax, lout, mout)
    np.testing.assert_array_equal(jhp.resize_alm(original, *limits), expected)
    np.testing.assert_array_equal(jax.jit(lambda a: jhp.resize_alm(a, *limits))(original), expected)
    actual = jhp.resize_alm(np.stack([original, original]), *limits)
    assert isinstance(actual, list)
    np.testing.assert_array_equal(actual, [expected, expected])
    np.testing.assert_array_equal(original, before)


def test_invalid_resize():
    """Reject incorrect sizes, dimensions and unsupported limits."""
    for alm, limits in [(np.zeros(2), (2, 2, 1, 1)), (np.zeros((1, 1, 1)), (0, 0, 0, 0)), (np.zeros(1), (0, 1, 0, 0))]:
        with pytest.raises(ValueError):
            jhp.resize_alm(alm, *limits)


def test_resize_alm_linear_gradients():
    """The resize kernel's JVP and VJP agree with its explicit linear map."""
    limits = (3, 2, 5, 3)
    values = jnp.arange(jhp.Alm.getsize(3, 2), dtype=jnp.float64)
    tangent = jnp.arange(values.size, dtype=jnp.float64) + 1
    function = lambda a: jhp.resize_alm(a, *limits)
    _, direction = jax.jvp(function, (values,), (tangent,))
    np.testing.assert_array_equal(direction, function(tangent))
    output, pullback = jax.vjp(function, values)
    cotangent = jnp.arange(output.size, dtype=jnp.float64) + 1
    gradient, = pullback(cotangent)
    np.testing.assert_allclose(jnp.vdot(direction, cotangent), jnp.vdot(tangent, gradient))
