"""Verify the conditional binary-scale recovery path."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_healpix._latitude import (
    _recover, _rescale, alm_to_modes, healpix_alm_to_modes,
    healpix_modes_to_alm, modes_to_alm,
)
from jax_healpix.pixelfunc import ring_geometry
from jax_healpix.sphtfunc import Alm

ducc0 = pytest.importorskip("ducc0")


def test_conditional_recovery_thresholds_and_mixed_blocks():
    """Zero exponents bypass recovery; mixed active exponents use ldexp."""
    values = jnp.array([[1.0, 2.0**-300, 2.0**300, 0.0]])
    exponent = jnp.array([[0, 256, -256, 0]], dtype=jnp.int32)
    active = jnp.array([True, True, True, True])
    expected = np.ldexp(np.asarray(values), np.asarray(exponent))
    np.testing.assert_array_equal(jax.jit(lambda v: _recover(v, exponent, active, True))(values), expected)
    zero_exp = jnp.zeros_like(exponent)
    np.testing.assert_array_equal(_recover(values, zero_exp, active, True), values)
    subnormal = jnp.asarray(np.array([[1.0, np.finfo(np.float64).tiny / 2,
                                       np.nextafter(0.0, 1.0)]]))
    subnormal_exp = jnp.zeros(subnormal.shape, dtype=jnp.int32)
    subnormal_active = jnp.ones((3,), dtype=bool)
    direct = jax.jit(lambda v: _recover(v, subnormal_exp, subnormal_active, True))(subnormal)
    scaled = jax.jit(lambda v: _recover(v, subnormal_exp, subnormal_active, False))(subnormal)
    np.testing.assert_array_equal(direct, scaled)
    # Inactive lanes cannot prevent the direct path; their results are masked
    # by the caller before any contraction or reduction.
    only_first = jnp.array([True, False, False, False])
    assert _recover(values, exponent, only_first, True)[0, 0] == 1
    first = jnp.array([2.0**-257, 2.0**257, 0.0, 2.0**-255, 2.0**255])
    second = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0])
    scaled_first, scaled_second, scales = _rescale(first, second, jnp.zeros(5, dtype=jnp.int32))
    np.testing.assert_array_equal(scales, np.array([-256, 256, 0, 0, 0]))
    np.testing.assert_array_equal(jnp.ldexp(scaled_first, scales), first)
    np.testing.assert_array_equal(jnp.ldexp(scaled_second, scales), second)


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("block_size", [None, 3])
def test_conditional_scaling_matches_controls_and_gradients(paired, block_size):
    """Both traversals preserve results, complex adjoints and derivatives."""
    nside, lmax, mmax = 2, 7, 4
    theta = jnp.array([0., 0.15, 0.8, np.pi / 2, 2.3, np.pi - 0.15, np.pi])
    rng = np.random.default_rng(861)
    alm = jnp.asarray(rng.normal(size=(2, Alm.getsize(lmax, mmax))) +
                      1j * rng.normal(size=(2, Alm.getsize(lmax, mmax))))
    modes = jnp.asarray(rng.normal(size=(2, theta.size, mmax + 1)) +
                        1j * rng.normal(size=(2, theta.size, mmax + 1)))
    if paired:
        synth = lambda a, flag: healpix_alm_to_modes(a, nside, lmax, mmax, tile_size=3,
                                                     order_block_size=block_size, scaling_fast_path=flag)
        transpose = lambda x, flag: healpix_modes_to_alm(x, nside, lmax, mmax, tile_size=3,
                                                         order_block_size=block_size, scaling_fast_path=flag)
    else:
        synth = lambda a, flag: alm_to_modes(a, theta, lmax, mmax, tile_size=3,
                                            order_block_size=block_size, scaling_fast_path=flag)
        transpose = lambda x, flag: modes_to_alm(x, theta, lmax, mmax, tile_size=3,
                                                 order_block_size=block_size, scaling_fast_path=flag)
    actual_modes = jax.jit(lambda a: synth(a, True))(alm)
    actual_alm = jax.jit(lambda x: transpose(x, True))(modes)
    np.testing.assert_allclose(actual_modes, synth(alm, False), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(actual_alm, transpose(modes, False), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.vdot(actual_modes, modes), np.vdot(alm, actual_alm), rtol=1e-11, atol=1e-11)
    for function, value in ((lambda a: synth(a, True), alm), (lambda x: transpose(x, True), modes)):
        direction = value * (0.2 + 0.1j)
        _, tangent = jax.jvp(function, (value,), (direction,))
        np.testing.assert_allclose(tangent, function(direction), rtol=1e-11, atol=1e-12)
        loss = lambda v: jnp.sum(jnp.abs(function(v))**2)
        eps = 1e-5
        numerical = (loss(value + eps * direction) - loss(value - eps * direction)) / (2 * eps)
        derivative = jnp.real(jnp.sum(jax.grad(loss)(value) * direction))
        np.testing.assert_allclose(derivative, numerical, rtol=1e-8, atol=1e-8)
        assert "callback" not in str(jax.make_jaxpr(function)(value))
    bad = np.ones(Alm.getsize(lmax, mmax), dtype=np.complex128)
    bad[0] = np.nan
    result = np.asarray(synth(bad, True))
    assert np.isnan(result[:, 0]).all() and np.isfinite(result[:, 1:]).all()
    bad_modes = np.ones((theta.size, mmax + 1), dtype=np.complex128)
    bad_modes[:, 2] = np.nan
    result = np.asarray(transpose(bad_modes, True))
    start = 2 * (2 * lmax + 1 - 2) // 2 + 2
    assert np.isfinite(result[:start]).all()
    assert np.isnan(result[start:start + lmax - 1]).all()
    assert np.isfinite(result[start + lmax - 1:]).all()


def test_conditional_scaling_angle_gradients():
    """Arbitrary-angle derivatives agree with the original scaled path."""
    theta = jnp.array([0.3, 0.9, 1.7, 2.7])
    alm = jnp.asarray(np.random.default_rng(12).normal(size=Alm.getsize(8, 5)), dtype=jnp.complex128)
    modes = jnp.asarray(np.random.default_rng(13).normal(size=(theta.size, 6)), dtype=jnp.complex128)
    functions = (lambda t, flag: alm_to_modes(alm, t, 8, 5, tile_size=3, scaling_fast_path=flag),
                 lambda t, flag: modes_to_alm(modes, t, 8, 5, tile_size=3, scaling_fast_path=flag))
    for function in functions:
        loss = lambda t, flag: jnp.sum(jnp.abs(function(t, flag))**2)
        np.testing.assert_allclose(jax.grad(lambda t: loss(t, True))(theta),
                                   jax.grad(lambda t: loss(t, False))(theta), rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("nside,lmax,mmax,indices", [
    (1024, 3071, 3071, [0, 1, 15, 511, 1023, 2047, 3071, 4093, 4094]),
])
def test_conditional_scaling_nside1024_selected_rings(nside, lmax, mmax, indices):
    """Degree-3071 transforms remain accurate at selected HEALPix rings."""
    theta = np.asarray(ring_geometry(nside).theta)[indices]
    rng = np.random.default_rng(1729)
    alm = rng.normal(size=Alm.getsize(lmax, mmax)) + 1j * rng.normal(size=Alm.getsize(lmax, mmax))
    modes = rng.normal(size=(len(theta), mmax + 1)) + 1j * rng.normal(size=(len(theta), mmax + 1))
    kw = dict(theta=theta, lmax=lmax, nthreads=1)
    for actual, expected in (
        (jax.jit(lambda a: alm_to_modes(a, theta, lmax, mmax, scaling_fast_path=True))(alm),
         ducc0.sht.alm2leg(alm=alm[None], **kw)[0]),
        (jax.jit(lambda x: modes_to_alm(x, theta, lmax, mmax, scaling_fast_path=True))(modes),
         ducc0.sht.leg2alm(leg=modes[None], **kw)[0]),
    ):
        delta = np.abs(np.asarray(actual) - expected)
        assert np.isfinite(actual).all()
        assert np.linalg.norm(delta.ravel()) / np.linalg.norm(expected.ravel()) < 1e-10
        assert np.max(delta) / np.max(np.abs(expected)) < 1e-9


def test_conditional_scaling_tiny_seed_recovery():
    """A tiny diagonal recovers near its turning point in both directions."""
    lmax, mmax = 2700, 400
    theta = np.array([0.15, np.pi - 0.15])
    alm = np.zeros(Alm.getsize(lmax, mmax), dtype=np.complex128)
    alm[mmax * (2 * lmax + 1 - mmax) // 2 + lmax] = 1
    modes = np.zeros((theta.size, mmax + 1), dtype=np.complex128)
    modes[:, mmax] = [1 + 0.2j, -0.5 + 0.7j]
    orders = np.arange(mmax + 1, dtype=np.int64)
    kw = dict(theta=theta, lmax=lmax, mval=orders,
              mstart=orders * (2 * lmax + 1 - orders) // 2, nthreads=1)
    expected_modes = ducc0.sht.alm2leg(alm=alm[None], **kw)[0]
    expected_alm = ducc0.sht.leg2alm(leg=modes[None], **kw)[0]
    actual_modes = jax.jit(lambda a: alm_to_modes(a, theta, lmax, mmax, tile_size=2, scaling_fast_path=True))(alm)
    actual_alm = jax.jit(lambda x: modes_to_alm(x, theta, lmax, mmax, tile_size=2, scaling_fast_path=True))(modes)
    assert np.max(np.abs(expected_modes[:, mmax])) > 1e-3
    np.testing.assert_allclose(actual_modes, expected_modes, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(actual_alm, expected_alm, rtol=1e-10, atol=1e-12)
