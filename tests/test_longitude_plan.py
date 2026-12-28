"""Checks for the experimental reusable longitude phase table."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_healpix._longitude import _make_phase_table, map_to_modes, modes_to_map

ducc0 = pytest.importorskip("ducc0")


@pytest.mark.parametrize("nside,mmax", [(1, 0), (1, 9), (2, 4), (5, 7), (5, 21)])
@pytest.mark.parametrize("fft_method", ["complex", "real"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_phase_table_reuse_against_ducc(nside, mmax, fft_method, dtype):
    """A dynamic table works with changed batched maps and modes in both directions."""
    rng = np.random.default_rng(1729 + nside + mmax)
    complex_dtype = np.complex64 if dtype == np.float32 else np.complex128
    info = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
    kwargs = {key: info[key] for key in ("nphi", "phi0", "ringstart")}
    plan = _make_phase_table(nside, mmax, dtype)
    assert plan.shape == (nside + 1, mmax + 1)
    assert plan.dtype == complex_dtype
    forward = jax.jit(lambda x, p: map_to_modes(x, nside, mmax, _fft_method=fft_method, _phase_table=p))
    reverse = jax.jit(lambda x, p: modes_to_map(x, nside, _fft_method=fft_method, _phase_table=p))
    for _ in range(2):
        sky = rng.normal(size=(2, 12 * nside**2)).astype(dtype)
        shape = (2, 4 * nside - 1, mmax + 1)
        modes = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(complex_dtype)
        sky_before, modes_before = sky.copy(), modes.copy()
        got_modes, got_sky = np.asarray(forward(sky, plan)), np.asarray(reverse(modes, plan))
        np.testing.assert_allclose(got_modes, map_to_modes(sky, nside, mmax, _fft_method=fft_method),
                                   rtol=1e-5 if dtype == np.float32 else 1e-11,
                                   atol=1e-5 if dtype == np.float32 else 1e-12)
        np.testing.assert_allclose(got_sky, modes_to_map(modes, nside, _fft_method=fft_method),
                                   rtol=1e-5 if dtype == np.float32 else 1e-11,
                                   atol=1e-5 if dtype == np.float32 else 1e-12)
        for i in range(2):
            expected_modes = ducc0.sht.map2leg(map=sky[i:i + 1], mmax=mmax, **kwargs)[0]
            expected_sky = ducc0.sht.leg2map(leg=modes[i:i + 1], **kwargs)[0]
            for actual, expected in ((got_modes[i], expected_modes), (got_sky[i], expected_sky)):
                relative_l2 = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
                assert relative_l2 < (1e-5 if dtype == np.float32 else 1e-11)
        np.testing.assert_array_equal(sky, sky_before)
        np.testing.assert_array_equal(modes, modes_before)


@pytest.mark.parametrize("fft_method", ["complex", "real"])
def test_phase_table_derivatives_and_adjoint(fft_method):
    """Input JVPs, VJPs and the packed-real adjoint survive phase reuse."""
    nside, mmax = 2, 9
    rng = np.random.default_rng(44)
    sky = jnp.asarray(rng.normal(size=12 * nside**2))
    sky_direction = jnp.asarray(rng.normal(size=sky.shape))
    shape = (4 * nside - 1, mmax + 1)
    modes = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    mode_direction = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    plan = _make_phase_table(nside, mmax, np.float64)
    planned = (lambda x: map_to_modes(x, nside, mmax, _fft_method=fft_method, _phase_table=plan),
               lambda x: modes_to_map(x, nside, _fft_method=fft_method, _phase_table=plan))
    original = (lambda x: map_to_modes(x, nside, mmax, _fft_method=fft_method),
                lambda x: modes_to_map(x, nside, _fft_method=fft_method))
    for candidate, control, value, direction in zip(planned, original, (sky, modes),
                                                      (sky_direction, mode_direction)):
        tangent = jax.jvp(candidate, (value,), (direction,))[1]
        expected = jax.jvp(control, (value,), (direction,))[1]
        np.testing.assert_allclose(tangent, expected, rtol=1e-11, atol=1e-12)
        loss = lambda function, x: jnp.sum(jnp.abs(function(x)) ** 2)
        np.testing.assert_allclose(jax.grad(lambda x: loss(candidate, x))(value),
                                   jax.grad(lambda x: loss(control, x))(value), rtol=1e-11, atol=1e-11)
    weights = jnp.r_[jnp.ones(1), 2 * jnp.ones(mmax)]
    lhs = jnp.vdot(sky, planned[1](modes)).real
    rhs = jnp.sum(weights * (jnp.conj(modes) * planned[0](sky)).real)
    np.testing.assert_allclose(lhs, rhs, rtol=1e-11, atol=1e-11)


def test_phase_table_validation():
    """Reject plans with incompatible sizes or precisions before execution."""
    table = _make_phase_table(2, 4, np.float64)
    with pytest.raises(ValueError):
        _make_phase_table(2, -1, np.float64)
    with pytest.raises(ValueError):
        _make_phase_table(2, 4, np.int32)
    with pytest.raises(ValueError):
        map_to_modes(np.ones(48), 2, 5, _phase_table=table)
    with pytest.raises(ValueError):
        modes_to_map(np.ones((7, 5), dtype=np.complex64), 2, _phase_table=table)
    with pytest.raises(ValueError):
        map_to_modes(np.ones(12), 1, 4, _phase_table=table)


def test_phase_table_is_a_reused_dynamic_argument():
    """A compiled call reads each supplied table instead of embedding a tracer."""
    nside, mmax = 2, 4
    table = _make_phase_table(nside, mmax, np.float64)
    alternate = table.at[:, 1].multiply(1j)
    sky = np.random.default_rng(76).normal(size=12 * nside**2)
    traces = []

    def forward(value, phase_table):
        traces.append(1)
        return map_to_modes(value, nside, mmax, _phase_table=phase_table)

    compiled = jax.jit(forward)
    original = compiled(sky, table)
    changed = compiled(sky, alternate)
    restored = compiled(sky, table)
    assert traces == [1]
    assert not np.allclose(original, changed)
    np.testing.assert_array_equal(original, restored)
    assert "callback" not in str(jax.make_jaxpr(forward)(sky, table))
