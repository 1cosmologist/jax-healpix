"""Independent checks of the two-degree scalar Legendre recurrence.

These NumPy helpers are a mathematical reference only; production continues
to use the one-degree JAX recurrence.
"""

import math

import numpy as np
import pytest

from jax_healpix.sphtfunc import Alm

ducc0 = pytest.importorskip("ducc0")
scipy_special = pytest.importorskip("scipy.special")


def epsilon(ell, m):
    """Return the normalized adjacent-degree coupling, zero at ell=m."""
    if ell <= m:
        return 0.0
    return math.sqrt((ell * ell - m * m) / (4 * ell * ell - 1))


def rescale_pair(previous, current, exponent):
    """Keep two consecutive parity states on a shared exact binary scale."""
    largest = max(abs(previous), abs(current))
    shift = 256 if 0 < largest < 2.0**-256 else -256 if largest > 2.0**256 else 0
    return math.ldexp(previous, shift), math.ldexp(current, shift), exponent - shift


def parity_basis(theta, lmax, m):
    """Generate scaled q_l for even l-m without dividing by cos(theta)."""
    x, sin = math.cos(theta), math.sin(theta)
    diagonal, exponent = 1 / math.sqrt(4 * math.pi), 0
    for order in range(m):
        diagonal *= -sin * math.sqrt((2 * order + 3) / (2 * order + 2))
        diagonal, _, exponent = rescale_pair(diagonal, 0.0, exponent)
    previous, current, exponent = rescale_pair(0.0, diagonal / epsilon(m + 1, m), exponent)
    result = []
    for ell in range(m, lmax + 1, 2):
        result.append(math.ldexp(current, exponent))
        if ell + 2 <= lmax:
            a, b, c = epsilon(ell + 1, m), epsilon(ell + 2, m), epsilon(ell + 3, m)
            following = ((x * x - b * b - a * a) * current - a * epsilon(ell, m) * previous) / (b * c)
            previous, current, exponent = rescale_pair(current, following, exponent)
    return np.asarray(result)


def basis_matrix(theta, lmax, m):
    """Build all degree columns from the shared parity basis."""
    result = np.zeros((len(theta), lmax - m + 1))
    for row, angle in enumerate(theta):
        q = parity_basis(float(angle), lmax, m)
        x = math.cos(float(angle))
        for j, ell in enumerate(range(m, lmax + 1, 2)):
            result[row, ell - m] = epsilon(ell + 1, m) * q[j]
            if j:
                result[row, ell - m] += epsilon(ell, m) * q[j - 1]
            if ell + 1 <= lmax:
                result[row, ell + 1 - m] = x * q[j]
    return result


def paired_synthesis(coefficients, north_theta, m):
    """Apply the coefficient transform and reconstruct paired ring values."""
    lmax = m + len(coefficients) - 1
    even, odd = np.zeros(len(north_theta), complex), np.zeros(len(north_theta), complex)
    for row, angle in enumerate(north_theta):
        basis = parity_basis(float(angle), lmax, m)
        for j, ell in enumerate(range(m, lmax + 1, 2)):
            q = basis[j]
            transformed = epsilon(ell + 1, m) * coefficients[ell - m]
            if ell + 2 <= lmax:
                transformed += epsilon(ell + 2, m) * coefficients[ell + 2 - m]
            even[row] += q * transformed
            if ell + 1 <= lmax:
                odd[row] += q * coefficients[ell + 1 - m]
    odd *= np.cos(north_theta)
    return np.concatenate((even[:-1] + odd[:-1], even[-1:], (even[:-1] - odd[:-1])[::-1]))


def paired_transpose(modes, north_theta, lmax, m):
    """Reverse reconstruction and coefficient preprocessing exactly."""
    count = len(north_theta)
    north, equator, south = modes[:count - 1], modes[count - 1:count], modes[count:][::-1]
    even = np.concatenate((north + south, equator))
    odd = np.concatenate(((north - south) * np.cos(north_theta[:-1]), np.zeros(1, complex)))
    result = np.zeros(lmax - m + 1, complex)
    q = np.stack([parity_basis(float(t), lmax, m) for t in north_theta])
    for j, ell in enumerate(range(m, lmax + 1, 2)):
        even_sum = np.dot(q[:, j], even)
        result[ell - m] += epsilon(ell + 1, m) * even_sum
        if ell + 2 <= lmax:
            result[ell + 2 - m] += epsilon(ell + 2, m) * even_sum
        if ell + 1 <= lmax:
            result[ell + 1 - m] += np.dot(q[:, j], odd)
    return result


@pytest.mark.parametrize("lmax,m", [(0, 0), (1, 0), (2, 0), (4, 1),
                                    (5, 2), (6, 3), (7, 6), (8, 8)])
def test_parity_basis_columns_against_scipy(lmax, m):
    """Each basis column agrees at poles, equator and asymmetric angles."""
    theta = np.array([0., 1e-6, 0.3, 1.2, np.pi / 2, 2.1, np.pi - 1e-6, np.pi])
    actual = basis_matrix(theta, lmax, m)
    expected = np.stack([scipy_special.sph_harm_y(ell, m, theta, 0).real
                         for ell in range(m, lmax + 1)], axis=-1)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("lmax,m", [(0, 0), (1, 0), (4, 1), (5, 2), (6, 3), (8, 8)])
def test_transformed_synthesis_and_exact_transpose(lmax, m):
    """The transformed coefficient sums and transpose match explicit matrices."""
    north_theta = np.array([0., 0.19, 0.83, np.pi / 2])
    theta = np.concatenate((north_theta, (np.pi - north_theta[:-1])[::-1]))
    reference = np.stack([scipy_special.sph_harm_y(ell, m, theta, 0).real
                          for ell in range(m, lmax + 1)], axis=-1)
    rng = np.random.default_rng(1729 + lmax)
    coefficients = rng.normal(size=lmax - m + 1) + 1j * rng.normal(size=lmax - m + 1)
    modes = rng.normal(size=len(theta)) + 1j * rng.normal(size=len(theta))
    actual = paired_synthesis(coefficients, north_theta, m)
    transpose = paired_transpose(modes, north_theta, lmax, m)
    np.testing.assert_allclose(actual, reference @ coefficients, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(transpose, reference.T @ modes, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.vdot(actual, modes), np.vdot(coefficients, transpose), rtol=1e-11, atol=1e-11)


def ducc_single_mode(theta, lmax, m):
    """Return an independent DUCC reference for one packed harmonic."""
    coefficients = np.zeros(Alm.getsize(lmax, m), dtype=np.complex128)
    start = m * (2 * lmax + 1 - m) // 2
    coefficients[start + lmax] = 1
    return ducc0.sht.alm2leg(alm=coefficients[None], theta=theta, lmax=lmax,
                            mval=np.array([m]), mstart=np.array([start]), nthreads=1)[0, :, 0]


def test_high_degree_turning_point_recovery():
    """Scaled parity states recover a tiny seed near its turning point."""
    lmax, m = 2700, 400
    theta = np.array([0.15, np.pi / 2, np.pi - 0.15])
    actual = basis_matrix(theta, lmax, m)[:, -1]
    expected = ducc_single_mode(theta, lmax, m)
    assert abs(expected[0]) > 1e-3
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-11)


@pytest.mark.xfail(reason="two-degree recurrence exceeds the relative-L2 gate near the pole")
def test_near_pole_degree_3071_accuracy_gate():
    """Track the known near-pole rounding limit without switching kernels."""
    lmax, m = 3071, 0
    theta = np.array([0.0, 1e-8, 1e-7, 1e-6, 0.01, np.pi / 2])
    actual = basis_matrix(theta, lmax, m)[:, -1]
    expected = ducc_single_mode(theta, lmax, m)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) <= 1e-10
