"""Healpy-style checks for the first scalar RING transforms."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_healpix as jhp
from jax_healpix._longitude import _make_phase_table
from jax_healpix.sphtfunc import _scalar_adjoint, _scalar_synthesis

hp = pytest.importorskip("healpy")
ducc = pytest.importorskip("ducc0")
special = pytest.importorskip("scipy.special")


def inputs(nside, lmax, mmax):
    """Return deterministic scalar inputs in healpy's packed layout."""
    rng = np.random.default_rng(1729)
    size = hp.Alm.getsize(lmax, mmax)
    alm = rng.normal(size=size) + 1j * rng.normal(size=size)
    alm[:lmax + 1] = alm[:lmax + 1].real
    return alm, rng.normal(size=12 * nside**2)


@pytest.mark.parametrize("nside,lmax,mmax", [
    (1, 0, 0), (1, 2, 1), (2, 1, 1), (2, 5, 2), (4, 8, 0),
    (4, 11, 11), (5, 9, 4), (8, 23, 23), (16, 11, 5), (16, 32, 16),
])
def test_scalar_directions_against_healpy_and_ducc(nside, lmax, mmax):
    """Check each direction separately for full and truncated packed orders."""
    alm, sky = inputs(nside, lmax, mmax)
    alm_before, sky_before = alm.copy(), sky.copy()
    geometry = ducc.healpix.Healpix_Base(nside, "RING").sht_info()
    kwargs = dict(lmax=lmax, mmax=mmax, spin=0, nthreads=1, **geometry)
    expected_map = hp.alm2map(alm, nside, lmax=lmax, mmax=mmax)
    expected_alm = hp.map2alm(sky, lmax=lmax, mmax=mmax, iter=0)
    np.testing.assert_allclose(jhp.alm2map(alm, nside, lmax, mmax), expected_map, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(jhp.map2alm(sky, lmax, mmax, iter=0), expected_alm, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(expected_map, ducc.sht.synthesis(alm=alm[None], **kwargs)[0], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(expected_alm, ducc.sht.adjoint_synthesis(map=sky[None], **kwargs)[0] * (4 * np.pi / sky.size), rtol=1e-11, atol=1e-12)
    np.testing.assert_array_equal(alm, alm_before)
    np.testing.assert_array_equal(sky, sky_before)


def test_direct_sums_monopole_modes_and_impulses():
    """Compare both operators with explicit complex spherical-harmonic sums."""
    nside, lmax, mmax = 2, 5, 4
    alm, _ = inputs(nside, lmax, mmax)
    alm[:] = 0
    alm[0] = np.sqrt(4 * np.pi)
    np.testing.assert_allclose(jhp.alm2map(alm, nside, lmax, mmax), 1, atol=1e-14)
    np.testing.assert_allclose(jhp.map2alm(np.ones(48), lmax=0, iter=0)[0], np.sqrt(4 * np.pi), atol=1e-14)
    alm[hp.Alm.getidx(lmax, 1, 0)] = 0.3
    alm[hp.Alm.getidx(lmax, 5, 4)] = 0.7 - 0.4j
    theta, phi = hp.pix2ang(nside, np.arange(48))
    harmonics = np.stack([special.sph_harm_y(ell, m, theta, phi)
                          for m in range(mmax + 1) for ell in range(m, lmax + 1)])
    weights = np.r_[np.ones(lmax + 1), np.full(alm.size - lmax - 1, 2)]
    expected_map = np.sum(weights[:, None] * (alm[:, None] * harmonics).real, axis=0)
    sky = np.zeros(48)
    sky[[0, 24, 47]] = [1, -0.4, 0.7]
    expected_alm = (4 * np.pi / 48) * (harmonics.conj() @ sky)
    np.testing.assert_allclose(jhp.alm2map(alm, nside, lmax, mmax), expected_map, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(jhp.map2alm(sky, lmax, mmax, iter=0), expected_alm, rtol=1e-11, atol=1e-12)


def test_defaults_inference_and_stacks():
    """Check inferred limits, output shapes, independent stacks and dtype."""
    nside, lmax, mmax = 2, 5, 2
    alm, sky = inputs(nside, lmax, mmax)
    assert jhp.alm2map(alm, nside, mmax=mmax).dtype == jnp.float64
    np.testing.assert_allclose(jhp.alm2map(alm, nside, mmax=mmax), hp.alm2map(alm, nside, mmax=mmax), atol=1e-12)
    with pytest.raises(ValueError):
        jhp.alm2map(np.zeros(18, dtype=complex), nside, mmax=mmax)
    np.testing.assert_allclose(jhp.map2alm(sky, iter=0), hp.map2alm(sky, iter=0), atol=1e-12)
    alms, skies = np.stack([alm, 2 * alm]), np.stack([sky, 2 * sky])
    np.testing.assert_allclose(jhp.alm2map(alms, nside, lmax, mmax, pol=False), hp.alm2map(alms, nside, lmax, mmax, pol=False), atol=1e-12)
    np.testing.assert_allclose(jhp.map2alm(skies, lmax, mmax, iter=0, pol=False), hp.map2alm(skies, lmax, mmax, iter=0, pol=False), atol=1e-12)
    assert jhp.map2alm(skies[:1], lmax, mmax, iter=0).shape == alm.shape
    assert jhp.map2alm(sky.astype(np.float32), lmax, mmax, iter=0).dtype == jnp.complex128
    with pytest.raises(NotImplementedError, match="polarized"):
        jhp.alm2map(alms, nside, lmax, mmax)
    with pytest.raises(NotImplementedError, match="polarized"):
        jhp.map2alm(skies, lmax, mmax, iter=0)


def test_round_trip_and_imaginary_zero_order():
    """Compare quadrature round trips without assuming exact inversion."""
    nside, lmax, mmax = 4, 7, 5
    alm, _ = inputs(nside, lmax, mmax)
    complex_zero = alm.copy()
    complex_zero[:lmax + 1] += 3j
    sky = jhp.alm2map(alm, nside, lmax, mmax)
    np.testing.assert_allclose(jhp.alm2map(complex_zero, nside, lmax, mmax), sky, atol=1e-12)
    result = jhp.map2alm(sky, lmax, mmax, iter=0)
    hp_result = hp.map2alm(hp.alm2map(alm, nside, lmax, mmax), lmax, mmax, iter=0)
    np.testing.assert_allclose(result - alm, hp_result - alm, atol=1e-12)


def test_compiled_batch_changed_values_and_no_callbacks():
    """Check public JIT and vmap with changed data and no host callbacks."""
    nside, lmax, mmax = 2, 4, 3
    alm, sky = inputs(nside, lmax, mmax)
    synth = jax.jit(lambda a: jhp.alm2map(a, nside, lmax, mmax))
    analysis = jax.jit(lambda x: jhp.map2alm(x, lmax, mmax, iter=0))
    for factor in (1, -0.7):
        np.testing.assert_allclose(synth(factor * alm), hp.alm2map(factor * alm, nside, lmax, mmax), atol=1e-12)
        np.testing.assert_allclose(analysis(factor * sky), hp.map2alm(factor * sky, lmax, mmax, iter=0), atol=1e-12)
    np.testing.assert_allclose(jax.vmap(synth)(jnp.stack([alm, 2 * alm])), jnp.stack([synth(alm), synth(2 * alm)]), atol=1e-12)
    assert "callback" not in str(jax.make_jaxpr(lambda x: jhp.map2alm(x, lmax, mmax, iter=0))(sky)).lower()


def test_adjoint_area_and_real_coordinate_derivatives():
    """Check packed-real adjoints, JVP, VJP and directional differences."""
    nside, lmax, mmax = 2, 4, 3
    alm, sky = inputs(nside, lmax, mmax)
    weights = np.r_[np.ones(lmax + 1), np.full(alm.size - lmax - 1, 2)]
    adjoint = _scalar_adjoint(jnp.asarray(sky), nside, lmax, mmax)
    np.testing.assert_allclose(np.dot(_scalar_synthesis(jnp.asarray(alm), nside, lmax, mmax), sky),
                               np.sum(weights * (alm.conj() * adjoint).real), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(jhp.map2alm(sky, lmax, mmax, iter=0), adjoint * (4 * np.pi / sky.size), atol=1e-12)
    coords = jnp.stack([alm.real, alm.imag])
    direction = jnp.arange(coords.size, dtype=jnp.float64).reshape(coords.shape) / coords.size
    synth = lambda v: jhp.alm2map(v[0] + 1j * v[1], nside, lmax, mmax)
    _, tangent = jax.jvp(synth, (coords,), (direction,))
    np.testing.assert_allclose(tangent, synth(direction), atol=1e-12)
    _, pullback = jax.vjp(synth, coords)
    gradient, = pullback(jnp.asarray(sky))
    expected_gradient = np.stack([weights * adjoint.real, weights * adjoint.imag])
    np.testing.assert_allclose(gradient, expected_gradient, atol=1e-11)
    eps = 1e-5
    np.testing.assert_allclose((synth(coords + eps * direction) - synth(coords - eps * direction)) / (2 * eps), tangent, rtol=1e-9, atol=1e-9)
    analyze = lambda x: jhp.map2alm(x, lmax, mmax, iter=0)
    _, d_alm = jax.jvp(analyze, (jnp.asarray(sky),), (jnp.ones_like(sky),))
    np.testing.assert_allclose(d_alm, analyze(jnp.ones_like(sky)), atol=1e-12)
    objective = lambda x: jnp.real(jnp.vdot(jnp.asarray(alm), analyze(x)))
    direction_map = jnp.arange(sky.size, dtype=jnp.float64) / sky.size
    derivative = jnp.vdot(jax.grad(objective)(jnp.asarray(sky)), direction_map)
    finite = (objective(sky + eps * direction_map) - objective(sky - eps * direction_map)) / (2 * eps)
    np.testing.assert_allclose(derivative, finite, rtol=1e-9, atol=1e-10)


def test_experimental_composition_paths():
    """Check ragged order blocks and reusable phases without public dispatch."""
    nside, lmax, mmax = 2, 5, 4
    alm, sky = inputs(nside, lmax, mmax)
    plan = _make_phase_table(nside, mmax, jnp.float64)
    for factor in (1, -0.5):
        for phase in (None, plan):
            options = dict(order_block_size=3, scaling_fast_path=True, phase_table=phase)
            np.testing.assert_allclose(_scalar_synthesis(jnp.asarray(factor * alm), nside, lmax, mmax, **options), hp.alm2map(factor * alm, nside, lmax, mmax), atol=1e-12)
            np.testing.assert_allclose(_scalar_adjoint(jnp.asarray(factor * sky), nside, lmax, mmax, **options) * (4 * math.pi / sky.size), hp.map2alm(factor * sky, lmax, mmax, iter=0), atol=1e-12)


def test_selected_cpu_synthesis_matches_healpy():
    """Check the public dispatch on the measured full-order CPU workload."""
    if jax.default_backend() != "cpu":
        pytest.skip("CPU-specific dispatch")
    nside, lmax = 128, 383
    alm, _ = inputs(nside, lmax, lmax)
    actual = jax.jit(lambda a: jhp.alm2map(a, nside, lmax, lmax))(alm)
    expected = hp.alm2map(alm, nside, lmax, lmax)
    error = np.abs(np.asarray(actual) - expected)
    assert np.linalg.norm(error) / np.linalg.norm(expected) <= 1e-10
    assert error.max() <= 1e-9 * np.abs(expected).max()


def test_invalid_and_unsupported_requests():
    """Reject malformed inputs and options that have not been implemented."""
    alm, sky = inputs(2, 3, 3)
    for kwargs in ({}, {"iter": 1}, {"iter": 0, "use_weights": True},
                   {"iter": 0, "use_pixel_weights": True}, {"iter": 0, "gal_cut": 2}):
        with pytest.raises(NotImplementedError):
            jhp.map2alm(sky, **kwargs)
    for kwargs in ({"pixwin": True}, {"fwhm": 0.1}, {"sigma": 0.1}):
        with pytest.raises(NotImplementedError):
            jhp.alm2map(alm, 2, **kwargs)
    with pytest.raises(NotImplementedError, match="masked"):
        jhp.map2alm(np.ma.array(sky, mask=False), iter=0)
    for bad in (np.zeros(0), np.zeros(49), np.zeros((1, 1, 48))):
        with pytest.raises(ValueError):
            jhp.map2alm(bad, iter=0)
    with pytest.raises(ValueError):
        jhp.alm2map(alm, 2, lmax=2)
    with pytest.raises(ValueError):
        jhp.map2alm(sky, lmax=2, mmax=3, iter=0)
    with pytest.raises(ValueError):
        jhp.map2alm(sky.astype(complex), iter=0)
