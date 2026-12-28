"""Check blocked degree/order traversal against independent controls."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_healpix._latitude import (
    alm_to_modes, healpix_alm_to_modes, healpix_modes_to_alm, modes_to_alm,
)
from jax_healpix.pixelfunc import ring_geometry
from jax_healpix.sphtfunc import Alm

ducc0 = pytest.importorskip("ducc0")


@pytest.mark.parametrize("lmax,mmax,width", [(0, 0, 4), (13, 0, 4), (13, 6, 4),
                                                (15, 15, 4), (18, 18, 7), (33, 30, 8)])
def test_block_schedule_covers_each_packed_pair_once(lmax, mmax, width):
    """The executed static chunks visit each valid degree/order exactly once."""
    visited = []
    for start in range(0, mmax + 1, width):
        for chunk in range((lmax + 16) // 16):
            if start + 16 * chunk > lmax:
                continue
            for offset in range(16):
                k = 16 * chunk + offset
                for m in range(start, start + width):
                    ell = m + k
                    if m <= mmax and ell <= lmax:
                        idx = m * (2 * lmax + 1 - m) // 2 + ell
                        assert idx == Alm.getidx(lmax, ell, m)
                        visited.append((ell, m))
    expected = {(ell, m) for m in range(mmax + 1) for ell in range(m, lmax + 1)}
    assert len(visited) == len(expected)
    assert set(visited) == expected


@pytest.mark.parametrize("lmax,mmax,width", [(0, 0, 4), (7, 0, 4), (9, 4, 3),
                                                (11, 7, 4), (13, 13, 7)])
@pytest.mark.parametrize("paired", [False, True])
def test_blocked_directions_match_controls(lmax, mmax, width, paired):
    """Blocked batches match both the rectangular scan and DUCC independently."""
    nside = 2
    theta = np.asarray(ring_geometry(nside).theta)
    rng = np.random.default_rng(1729 + lmax)
    alm = rng.normal(size=(2, Alm.getsize(lmax, mmax))) + 1j * rng.normal(size=(2, Alm.getsize(lmax, mmax)))
    modes = rng.normal(size=(2, len(theta), mmax + 1)) + 1j * rng.normal(size=(2, len(theta), mmax + 1))
    if paired:
        synth = lambda a, b: healpix_alm_to_modes(a, nside, lmax, mmax, tile_size=3, order_block_size=b)
        transpose = lambda x, b: healpix_modes_to_alm(x, nside, lmax, mmax, tile_size=3, order_block_size=b)
    else:
        synth = lambda a, b: alm_to_modes(a, theta, lmax, mmax, tile_size=3, order_block_size=b)
        transpose = lambda x, b: modes_to_alm(x, theta, lmax, mmax, tile_size=3, order_block_size=b)
    actual_modes = jax.jit(lambda a: synth(a, width))(alm)
    actual_alm = jax.jit(lambda x: transpose(x, width))(modes)
    orders = np.arange(mmax + 1, dtype=np.int64)
    kw = dict(theta=theta, lmax=lmax, mval=orders,
              mstart=orders * (2 * lmax + 1 - orders) // 2, nthreads=1)
    expected_modes = np.stack([ducc0.sht.alm2leg(alm=a[None], **kw)[0] for a in alm])
    expected_alm = np.stack([ducc0.sht.leg2alm(leg=x[None], **kw)[0] for x in modes])
    for actual, general, expected in ((actual_modes, synth(alm, None), expected_modes),
                                      (actual_alm, transpose(modes, None), expected_alm)):
        np.testing.assert_allclose(actual, general, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.vdot(actual_modes, modes), np.vdot(alm, actual_alm),
                               rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("paired", [False, True])
def test_blocked_gradients_and_nonfinite_isolation(paired):
    """Static chunk bounds support input derivatives and isolate NaN orders."""
    nside, lmax, mmax, width = 2, 6, 4, 3
    theta = jnp.asarray(ring_geometry(nside).theta)
    rng = np.random.default_rng(58)
    alm = jnp.asarray(rng.normal(size=Alm.getsize(lmax, mmax)), dtype=jnp.complex128)
    modes = jnp.asarray(rng.normal(size=(theta.size, mmax + 1)), dtype=jnp.complex128)
    if paired:
        synth = lambda a: healpix_alm_to_modes(a, nside, lmax, mmax, tile_size=3, order_block_size=width)
        transpose = lambda x: healpix_modes_to_alm(x, nside, lmax, mmax, tile_size=3, order_block_size=width)
    else:
        synth = lambda a: alm_to_modes(a, theta, lmax, mmax, tile_size=3, order_block_size=width)
        transpose = lambda x: modes_to_alm(x, theta, lmax, mmax, tile_size=3, order_block_size=width)
    for function, value in ((synth, alm), (transpose, modes)):
        direction = value * (0.2 + 0.1j)
        _, tangent = jax.jvp(function, (value,), (direction,))
        np.testing.assert_allclose(tangent, function(direction), rtol=1e-11, atol=1e-12)
        loss = lambda x: jnp.sum(jnp.abs(function(x))**2)
        eps = 1e-5
        numerical = (loss(value + eps * direction) - loss(value - eps * direction)) / (2 * eps)
        derivative = jnp.real(jnp.sum(jax.grad(loss)(value) * direction))
        np.testing.assert_allclose(derivative, numerical, rtol=1e-8, atol=1e-8)
    bad = np.ones(Alm.getsize(lmax, mmax), dtype=np.complex128)
    bad[0] = np.nan
    result = np.asarray(jax.jit(synth)(bad))
    assert np.isnan(result[:, 0]).all()
    assert np.isfinite(result[:, 1:]).all()
    bad_modes = np.ones((theta.size, mmax + 1), dtype=np.complex128)
    bad_modes[:, 2] = np.nan
    result = np.asarray(jax.jit(transpose)(bad_modes))
    start = 2 * (2 * lmax + 1 - 2) // 2 + 2
    assert np.isfinite(result[:start]).all()
    assert np.isnan(result[start:start + lmax - 1]).all()
    assert np.isfinite(result[start + lmax - 1:]).all()


def test_blocked_general_angle_derivatives():
    """Angle derivatives agree with finite differences on the general path."""
    theta = jnp.array([0.3, 0.9, 1.7, 2.7])
    direction = jnp.array([0.1, -0.2, 0.3, -0.1])
    alm = jnp.asarray(np.random.default_rng(12).normal(size=Alm.getsize(8, 5)), dtype=jnp.complex128)
    modes = jnp.asarray(np.random.default_rng(13).normal(size=(theta.size, 6)), dtype=jnp.complex128)
    functions = (lambda t: alm_to_modes(alm, t, 8, 5, tile_size=3, order_block_size=4),
                 lambda t: modes_to_alm(modes, t, 8, 5, tile_size=3, order_block_size=4))
    for function in functions:
        loss = lambda t: jnp.sum(jnp.abs(function(t))**2)
        eps = 1e-5
        difference = (loss(theta + eps * direction) - loss(theta - eps * direction)) / (2 * eps)
        derivative = jnp.vdot(jax.grad(loss)(theta), direction)
        np.testing.assert_allclose(derivative, difference, rtol=1e-8, atol=1e-8)


def test_blocked_tiny_seed_recovery_high_degree():
    """Blocked scans retain recoverable high-degree polar contributions."""
    lmax, mmax, width = 2700, 400, 64
    theta = np.array([0.15, np.pi - 0.15])
    alm = np.zeros(Alm.getsize(lmax, mmax), dtype=np.complex128)
    alm[mmax * (2 * lmax + 1 - mmax) // 2 + lmax] = 1
    modes = np.zeros((theta.size, mmax + 1), dtype=np.complex128)
    modes[:, mmax] = [1 + 0.2j, -0.5 + 0.7j]
    order = np.arange(mmax + 1, dtype=np.int64)
    kw = dict(theta=theta, lmax=lmax, mval=order,
              mstart=order * (2 * lmax + 1 - order) // 2, nthreads=1)
    expected_modes = ducc0.sht.alm2leg(alm=alm[None], **kw)[0]
    expected_alm = ducc0.sht.leg2alm(leg=modes[None], **kw)[0]
    actual_modes = jax.jit(lambda a: alm_to_modes(a, theta, lmax, mmax, tile_size=2,
                                                   order_block_size=width))(alm)
    actual_alm = jax.jit(lambda x: modes_to_alm(x, theta, lmax, mmax, tile_size=2,
                                                order_block_size=width))(modes)
    assert np.max(np.abs(expected_modes[:, mmax])) > 1e-3
    assert np.isfinite(actual_modes).all() and np.isfinite(actual_alm).all()
    np.testing.assert_allclose(actual_modes, expected_modes, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(actual_alm, expected_alm, rtol=1e-10, atol=1e-12)
