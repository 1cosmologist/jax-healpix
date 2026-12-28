"""Independent scalar Legendre stage checks, including high-degree modes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_healpix._latitude import (
    _rescale, alm_to_modes, healpix_alm_to_modes, healpix_modes_to_alm,
    modes_to_alm,
)
from jax_healpix.pixelfunc import ring_geometry
from jax_healpix.sphtfunc import Alm

ducc0 = pytest.importorskip("ducc0")
scipy_special = pytest.importorskip("scipy.special")


def reference_kwargs(theta, lmax, mmax):
    """Describe the same truncated m-major layout to DUCC."""
    order = np.arange(mmax + 1, dtype=np.int64)
    return dict(theta=np.asarray(theta), lmax=lmax, mval=order,
                mstart=order * (2 * lmax + 1 - order) // 2, nthreads=1)


def test_rescale_extreme_pairs():
    """Both recurrence states retain their shared scale at extreme magnitudes."""
    first = np.array([2.**-300, -2.**300, 1., 0., 2.**-300])
    second = np.array([2.**-400, 2.**301, 2.**-950, 0., -2.**-900])
    exponent = np.array([-300, 500, 0, 12, -700], dtype=np.int32)
    shift = np.array([256, -256, 0, 0, 256], dtype=np.int32)
    scaled_first, scaled_second, scaled_exponent = jax.jit(_rescale)(first, second, exponent)
    np.testing.assert_array_equal(scaled_first, np.ldexp(first, shift))
    np.testing.assert_array_equal(scaled_second, np.ldexp(second, shift))
    np.testing.assert_array_equal(scaled_exponent, exponent - shift)


def test_nonfinite_values_stay_in_their_order():
    """An inactive order must not pick up a NaN from an unrelated order."""
    lmax = mmax = 4
    theta = np.array([0.4, 1.2])
    alm = np.ones(Alm.getsize(lmax, mmax), dtype=np.complex128)
    alm[0] = np.nan
    modes = np.asarray(jax.jit(lambda a: alm_to_modes(a, theta, lmax, mmax))(alm))
    assert np.isnan(modes[:, 0]).all()
    assert np.isfinite(modes[:, 1:]).all()

    modes = np.ones((theta.size, mmax + 1), dtype=np.complex128)
    modes[:, 2] = np.nan
    result = np.asarray(jax.jit(lambda x: modes_to_alm(x, theta, lmax, mmax))(modes))
    m2_start = 2 * (2 * lmax + 1 - 2) // 2 + 2
    assert np.isfinite(result[:m2_start]).all()
    assert np.isnan(result[m2_start:m2_start + lmax - 1]).all()
    assert np.isfinite(result[m2_start + lmax - 1:]).all()


@pytest.mark.parametrize("nside,lmax,mmax", [(1, 0, 0), (2, 5, 0), (4, 11, 5),
                                               (5, 14, 14), (16, 47, 47)])
def test_directions_against_ducc(nside, lmax, mmax):
    """Both directions agree independently, including truncated order layouts."""
    theta = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()["theta"]
    candidate_theta = ring_geometry(nside).theta
    rng = np.random.default_rng(1729 + nside)
    size = Alm.getsize(lmax, mmax)
    alm = rng.standard_normal(size) + 1j * rng.standard_normal(size)
    modes = rng.standard_normal((theta.size, mmax + 1)) + 1j * rng.standard_normal((theta.size, mmax + 1))
    kw = reference_kwargs(theta, lmax, mmax)
    expected_modes = ducc0.sht.alm2leg(alm=alm[None], **kw)[0]
    expected_alm = ducc0.sht.leg2alm(leg=modes[None], **kw)[0]
    np.testing.assert_allclose(alm_to_modes(alm, candidate_theta, lmax, mmax), expected_modes, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(modes_to_alm(modes, candidate_theta, lmax, mmax), expected_alm, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("ell,m", [(0, 0), (1, 0), (3, 2), (6, 6), (10, 3)])
def test_normalized_harmonics(ell, m):
    """Individual modes match SciPy, including pole and equatorial parity."""
    theta = np.array([0., 0.12, 0.7, np.pi / 2, np.pi - 0.7, np.pi])
    alm = np.zeros(Alm.getsize(ell, m), dtype=np.complex128)
    alm[m * (2 * ell + 1 - m) // 2 + ell] = 1
    actual = np.asarray(alm_to_modes(alm, theta, ell, m))[:, m]
    np.testing.assert_allclose(actual, scipy_special.sph_harm_y(ell, m, theta, 0), rtol=1e-11, atol=1e-12)


def test_jit_batches_adjoint_and_gradients():
    """Compiled batches and derivatives preserve the complex transpose."""
    lmax, mmax = 9, 6
    theta = np.linspace(0.1, np.pi - 0.1, 9)
    rng = np.random.default_rng(71)
    alm = jnp.asarray(rng.normal(size=(2, Alm.getsize(lmax, mmax))) + 1j * rng.normal(size=(2, Alm.getsize(lmax, mmax))))
    modes = jnp.asarray(rng.normal(size=(2, theta.size, mmax + 1)) + 1j * rng.normal(size=(2, theta.size, mmax + 1)))
    synthesis = lambda x: alm_to_modes(x, theta, lmax, mmax, tile_size=4)
    transpose = lambda x: modes_to_alm(x, theta, lmax, mmax, tile_size=4)
    actual = jax.jit(synthesis)(alm)
    adjoint = jax.jit(transpose)(modes)
    np.testing.assert_allclose(actual, jax.vmap(synthesis)(alm), atol=1e-12)
    np.testing.assert_allclose(adjoint, jax.vmap(transpose)(modes), atol=1e-12)
    np.testing.assert_allclose(np.vdot(actual, modes), np.vdot(alm, adjoint), rtol=1e-11, atol=1e-11)
    for function, value, direction in ((synthesis, alm, alm * (0.2 + 0.1j)),
                                       (transpose, modes, modes * (0.2 - 0.1j))):
        _, tangent = jax.jvp(function, (value,), (direction,))
        np.testing.assert_allclose(tangent, function(direction), rtol=1e-11, atol=1e-12)
        loss = lambda v: jnp.sum(jnp.abs(function(v))**2)
        eps = 1e-5
        numerical = (loss(value + eps * direction) - loss(value - eps * direction)) / (2 * eps)
        derivative = jnp.real(jnp.sum(jax.grad(loss)(value) * direction))
        np.testing.assert_allclose(derivative, numerical, rtol=1e-8, atol=1e-8)
        assert "callback" not in str(jax.make_jaxpr(function)(value))


def test_tiny_seed_recovery_high_degree():
    """An unrepresentably small diagonal must recover near its turning point."""
    lmax, mmax = 2700, 400
    theta = np.array([0.15, np.pi - 0.15])
    alm = np.zeros(Alm.getsize(lmax, mmax), dtype=np.complex128)
    alm[mmax * (2 * lmax + 1 - mmax) // 2 + lmax] = 1
    expected = ducc0.sht.alm2leg(alm=alm[None], **reference_kwargs(theta, lmax, mmax))[0]
    actual = jax.jit(lambda a: alm_to_modes(a, theta, lmax, mmax, tile_size=2))(alm)
    assert np.max(np.abs(expected[:, mmax])) > 1e-3
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
    modes = np.zeros((theta.size, mmax + 1), dtype=np.complex128)
    modes[:, mmax] = [1 + 0.2j, -0.5 + 0.7j]
    expected_alm = ducc0.sht.leg2alm(leg=modes[None], **reference_kwargs(theta, lmax, mmax))[0]
    actual_alm = jax.jit(lambda x: modes_to_alm(x, theta, lmax, mmax, tile_size=2))(modes)
    assert np.isfinite(actual_alm).all()
    np.testing.assert_allclose(actual_alm, expected_alm, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("nside", [128, 256])
def test_high_resolution_full_ring_accuracy(nside):
    """Both full-ring directions meet the FP64 global high-resolution budgets."""
    lmax = mmax = 3 * nside - 1
    theta = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()["theta"]
    candidate_theta = ring_geometry(nside).theta
    rng = np.random.default_rng(1729)
    size = Alm.getsize(lmax, mmax)
    alm = rng.standard_normal(size) + 1j * rng.standard_normal(size)
    modes = rng.standard_normal((theta.size, mmax + 1)) + 1j * rng.standard_normal((theta.size, mmax + 1))
    kw = reference_kwargs(theta, lmax, mmax)
    directions = (
        (jax.jit(lambda x: alm_to_modes(x, candidate_theta, lmax, mmax))(alm),
         ducc0.sht.alm2leg(alm=alm[None], **kw)[0]),
        (jax.jit(lambda x: modes_to_alm(x, candidate_theta, lmax, mmax))(modes),
         ducc0.sht.leg2alm(leg=modes[None], **kw)[0]),
    )
    for actual, expected in directions:
        delta = np.abs(np.asarray(actual) - expected)
        assert np.isfinite(actual).all()
        assert np.linalg.norm(delta.ravel()) / np.linalg.norm(expected.ravel()) < 1e-10
        assert np.max(delta) / np.max(np.abs(expected)) < 1e-9


def test_nside1024_selected_rings():
    """Full-order degree-3071 transforms agree at polar and equatorial rings."""
    nside = 1024
    lmax = mmax = 3 * nside - 1
    indices = np.array([0, 1, 15, 511, 1023, 2047, 3071, 4093, 4094])
    reference_theta = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()["theta"][indices]
    theta = np.asarray(ring_geometry(nside).theta)[indices]
    rng = np.random.default_rng(1729)
    size = Alm.getsize(lmax, mmax)
    alm = rng.standard_normal(size) + 1j * rng.standard_normal(size)
    modes = rng.standard_normal((theta.size, mmax + 1)) + 1j * rng.standard_normal((theta.size, mmax + 1))
    kw = reference_kwargs(reference_theta, lmax, mmax)
    for candidate, value, expected in (
        (alm_to_modes, alm,
         lambda: ducc0.sht.alm2leg(alm=alm[None], **kw)[0]),
        (modes_to_alm, modes,
         lambda: ducc0.sht.leg2alm(leg=modes[None], **kw)[0]),
    ):
        actual = np.asarray(jax.jit(lambda x, t: candidate(x, t, lmax, mmax))(value, theta))
        reference = expected()
        delta = np.abs(actual - reference)
        assert np.isfinite(actual).all()
        assert np.linalg.norm(delta.ravel()) / np.linalg.norm(reference.ravel()) < 1e-10
        assert np.max(delta) / np.max(np.abs(reference)) < 1e-9


def test_angle_derivative():
    """A directional derivative in colatitude agrees with finite differences."""
    theta = jnp.array([0.3, 0.9, 1.7, 2.7])
    direction = jnp.array([0.1, -0.2, 0.3, -0.1])
    alm = jnp.asarray(np.random.default_rng(12).normal(size=Alm.getsize(8, 5)), dtype=jnp.complex128)
    function = lambda t: jnp.sum(jnp.abs(alm_to_modes(alm, t, 8, 5, tile_size=4))**2)
    eps = 1e-5
    difference = (function(theta + eps * direction) - function(theta - eps * direction)) / (2 * eps)
    derivative = jnp.vdot(jax.grad(function)(theta), direction)
    np.testing.assert_allclose(derivative, difference, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("nside,lmax,mmax,tile_size", [
    (1, 0, 0, 1), (1, 2, 1, 1), (2, 5, 2, 3),
    (4, 11, 7, 3), (5, 9, 9, 4), (8, 13, 0, 5),
])
def test_healpix_pairing_against_general_and_ducc(nside, lmax, mmax, tile_size):
    """Both paired directions match arbitrary-angle and DUCC batched controls."""
    theta = np.asarray(ring_geometry(nside).theta)
    rng = np.random.default_rng(1729 + nside)
    shape = (2, Alm.getsize(lmax, mmax))
    alm = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    shape = (2, theta.size, mmax + 1)
    modes = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    synth = lambda x: healpix_alm_to_modes(x, nside, lmax, mmax, tile_size=tile_size)
    transpose = lambda x: healpix_modes_to_alm(x, nside, lmax, mmax, tile_size=tile_size)
    actual_modes, actual_alm = jax.jit(synth)(alm), jax.jit(transpose)(modes)
    general_modes = alm_to_modes(alm, theta, lmax, mmax, tile_size=tile_size)
    general_alm = modes_to_alm(modes, theta, lmax, mmax, tile_size=tile_size)
    kw = reference_kwargs(theta, lmax, mmax)
    expected_modes = np.stack([ducc0.sht.alm2leg(alm=a[None], **kw)[0] for a in alm])
    expected_alm = np.stack([ducc0.sht.leg2alm(leg=x[None], **kw)[0] for x in modes])
    for actual, general, expected in ((actual_modes, general_modes, expected_modes),
                                      (actual_alm, general_alm, expected_alm)):
        np.testing.assert_allclose(actual, general, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.vdot(actual_modes, modes), np.vdot(alm, actual_alm),
                               rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("ell,m", [(2, 2), (3, 2), (4, 2), (5, 2)])
def test_healpix_pairing_single_mode_parity(ell, m):
    """Single modes have the right hemisphere and equator parity."""
    nside, lmax, mmax = 2, 5, 3
    alm = np.zeros(Alm.getsize(lmax, mmax), dtype=np.complex128)
    alm[m * (2 * lmax + 1 - m) // 2 + ell] = 1 + 0.4j
    result = np.asarray(healpix_alm_to_modes(alm, nside, lmax, mmax, tile_size=3))
    north = result[:2 * nside - 1, m]
    south = result[2 * nside:, m][::-1]
    np.testing.assert_allclose(south, (-1)**(ell - m) * north, atol=1e-12)
    if (ell - m) % 2:
        assert result[2 * nside - 1, m] == 0


def test_healpix_pairing_transpose_impulses():
    """North, south and equator impulses exercise the transpose signs."""
    nside, lmax, mmax = 2, 7, 4
    theta = np.asarray(ring_geometry(nside).theta)
    impulses = np.zeros((3, theta.size, mmax + 1), dtype=np.complex128)
    impulses[0, 1] = 1 + 0.5j
    impulses[1, -2] = 1 + 0.5j
    impulses[2, 2 * nside - 1] = 1 + 0.5j
    actual = np.asarray(healpix_modes_to_alm(impulses, nside, lmax, mmax, tile_size=3))
    general = modes_to_alm(impulses, theta, lmax, mmax, tile_size=3)
    kw = reference_kwargs(theta, lmax, mmax)
    reference = np.stack([ducc0.sht.leg2alm(leg=x[None], **kw)[0] for x in impulses])
    np.testing.assert_allclose(actual, general, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(actual, reference, rtol=1e-11, atol=1e-12)
    for m in range(mmax + 1):
        for ell in range(m, lmax + 1):
            idx = m * (2 * lmax + 1 - m) // 2 + ell
            np.testing.assert_allclose(actual[1, idx], (-1)**(ell - m) * actual[0, idx], atol=1e-12)
            if (ell - m) % 2:
                assert actual[2, idx] == 0


def test_healpix_pairing_multiple_batch_axes():
    """All leading batch axes retain the general operators' shape and values."""
    nside, lmax, mmax = 2, 4, 3
    theta = np.asarray(ring_geometry(nside).theta)
    rng = np.random.default_rng(19)
    shape = (2, 3, Alm.getsize(lmax, mmax))
    alm = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    shape = (2, 3, theta.size, mmax + 1)
    modes = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    np.testing.assert_allclose(healpix_alm_to_modes(alm, nside, lmax, mmax, tile_size=3),
                               alm_to_modes(alm, theta, lmax, mmax, tile_size=3), atol=1e-12)
    np.testing.assert_allclose(healpix_modes_to_alm(modes, nside, lmax, mmax, tile_size=3),
                               modes_to_alm(modes, theta, lmax, mmax, tile_size=3), atol=1e-12)


def test_healpix_pairing_gradients_and_nonfinite_isolation():
    """Pairing preserves input derivatives and isolates NaNs across orders."""
    nside, lmax, mmax = 2, 6, 4
    rng = np.random.default_rng(91)
    alm = jnp.asarray(rng.normal(size=Alm.getsize(lmax, mmax)), dtype=jnp.complex128)
    modes = jnp.asarray(rng.normal(size=(4 * nside - 1, mmax + 1)), dtype=jnp.complex128)
    synth = lambda x: healpix_alm_to_modes(x, nside, lmax, mmax, tile_size=3)
    transpose = lambda x: healpix_modes_to_alm(x, nside, lmax, mmax, tile_size=3)
    for function, value in ((synth, alm), (transpose, modes)):
        direction = value * (0.2 + 0.1j)
        _, tangent = jax.jvp(function, (value,), (direction,))
        np.testing.assert_allclose(tangent, function(direction), rtol=1e-11, atol=1e-12)
        loss = lambda x: jnp.sum(jnp.abs(function(x))**2)
        eps = 1e-5
        numerical = (loss(value + eps * direction) - loss(value - eps * direction)) / (2 * eps)
        derivative = jnp.real(jnp.sum(jax.grad(loss)(value) * direction))
        np.testing.assert_allclose(derivative, numerical, rtol=1e-8, atol=1e-8)
        assert "callback" not in str(jax.make_jaxpr(function)(value))
    bad_alm = np.ones(Alm.getsize(lmax, mmax), dtype=np.complex128)
    bad_alm[0] = np.nan
    result = np.asarray(synth(bad_alm))
    assert np.isnan(result[:, 0]).all()
    assert np.isfinite(result[:, 1:]).all()
    bad_modes = np.ones((4 * nside - 1, mmax + 1), dtype=np.complex128)
    bad_modes[:, 2] = np.nan
    result = np.asarray(transpose(bad_modes))
    start = 2 * (2 * lmax + 1 - 2) // 2 + 2
    assert np.isfinite(result[:start]).all()
    assert np.isnan(result[start:start + lmax - 1]).all()
    assert np.isfinite(result[start + lmax - 1:]).all()


def test_general_angle_derivative_for_independently_perturbed_pairs():
    """The general path differentiates both members of a symmetric pair."""
    theta = jnp.asarray(ring_geometry(2).theta)
    direction = jnp.array([0.3, -0.1, 0.2, 0.4, -0.3, 0.5, -0.2])
    alm = jnp.asarray(np.random.default_rng(83).normal(size=Alm.getsize(5, 3)), dtype=jnp.complex128)
    modes = jnp.asarray(np.random.default_rng(84).normal(size=(theta.size, 4)), dtype=jnp.complex128)
    eps = 1e-5
    for function in (lambda t: alm_to_modes(alm, t, 5, 3, tile_size=3),
                     lambda t: modes_to_alm(modes, t, 5, 3, tile_size=3)):
        loss = lambda t: jnp.sum(jnp.abs(function(t))**2)
        numerical = (loss(theta + eps * direction) - loss(theta - eps * direction)) / (2 * eps)
        np.testing.assert_allclose(jnp.vdot(jax.grad(loss)(theta), direction), numerical,
                                   rtol=1e-8, atol=1e-8)


def test_validation():
    """Reject incompatible limits, shapes, and dtypes at the boundary."""
    with pytest.raises(ValueError):
        alm_to_modes(np.ones(1, complex), np.array([]), 0, 0)
    with pytest.raises(ValueError):
        alm_to_modes(np.ones(1, complex), np.array([1.]), 0, 1)
    with pytest.raises(ValueError):
        alm_to_modes(np.ones(1), np.array([1.]), 0, 0)
    with pytest.raises(ValueError):
        alm_to_modes(np.ones(1, dtype=np.complex64), np.array([1.]), 0, 0)
    with pytest.raises(ValueError):
        modes_to_alm(np.ones((1, 2), complex), np.array([1.]), 0, 0)
