"""Independent low-resolution checks of the frozen healpy/DUCC references."""

import numpy as np
import pytest

hp = pytest.importorskip("healpy")
ducc0 = pytest.importorskip("ducc0")
scipy_special = pytest.importorskip("scipy.special")


def direct_scalar_sum(alm, lmax, theta, phi):
    """Evaluate packed real-sky harmonics using SciPy's (ell, m, theta, phi)."""
    result = np.zeros_like(theta)
    for m in range(lmax + 1):
        for ell in range(m, lmax + 1):
            index = m * (2 * lmax + 1 - m) // 2 + ell
            mode = alm[index] * scipy_special.sph_harm_y(ell, m, theta, phi)
            result += mode.real if m == 0 else 2 * mode.real
    return result


def direct_uniform_analysis(sky, lmax, theta, phi):
    """Sum conjugate harmonics with the uniform HEALPix pixel-area weight."""
    result = np.empty((lmax + 1) * (lmax + 2) // 2, dtype=complex)
    for m in range(lmax + 1):
        for ell in range(m, lmax + 1):
            index = m * (2 * lmax + 1 - m) // 2 + ell
            harmonic = scipy_special.sph_harm_y(ell, m, theta, phi)
            result[index] = (4 * np.pi / sky.size) * np.sum(sky * harmonic.conj())
    return result


def geometry(nside):
    """Return independent DUCC RING descriptors and expanded pixel angles."""
    info = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
    theta = np.repeat(info["theta"], info["nphi"].astype(int))
    phi = np.concatenate([
        first + 2 * np.pi * np.arange(int(length)) / int(length)
        for first, length in zip(info["phi0"], info["nphi"])
    ])
    return info, theta, phi


def test_nside2_ring_geometry():
    """Freeze starts, lengths, longitude offsets, and reference pixel centers."""
    info, theta, phi = geometry(2)
    np.testing.assert_array_equal(info["nphi"], [4, 8, 8, 8, 8, 8, 4])
    np.testing.assert_array_equal(info["ringstart"], [0, 4, 12, 20, 28, 36, 44])
    np.testing.assert_allclose(info["phi0"], np.pi * np.array([1/4, 1/8, 0, 1/8, 0, 1/8, 1/4]), atol=1e-15)
    hp_theta, hp_phi = hp.pix2ang(2, np.arange(48))
    np.testing.assert_allclose(theta, hp_theta, atol=1e-15)
    np.testing.assert_allclose(np.exp(1j * phi), np.exp(1j * hp_phi), atol=1e-14)


@pytest.mark.parametrize("mode", ["monopole", "complex_m1", "random"])
def test_scalar_synthesis_against_direct_sum(reference_sky, mode):
    """Compare healpy and DUCC synthesis independently to direct harmonics."""
    nside, lmax = reference_sky["nside"], reference_sky["lmax"]
    info, theta, phi = geometry(nside)
    alm = np.zeros(hp.Alm.getsize(lmax), dtype=complex)
    if mode == "monopole":
        alm[0] = np.sqrt(4 * np.pi)
    elif mode == "complex_m1":
        alm[hp.Alm.getidx(lmax, 2, 1)] = 0.7 - 0.4j
    else:
        alm = reference_sky["alms"][0]
    expected = direct_scalar_sum(alm, lmax, theta, phi)
    if mode == "monopole":
        np.testing.assert_allclose(expected, 1, atol=1e-14)
    hp_map = hp.alm2map(alm, nside, lmax=lmax)
    ducc_map = ducc0.sht.synthesis(alm=alm[None], lmax=lmax, spin=0, nthreads=1, **info)[0]
    np.testing.assert_allclose(hp_map, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(ducc_map, expected, rtol=1e-11, atol=1e-12)


def test_uniform_analysis_and_adjoint(reference_sky):
    """Verify area scaling and the packed-real adjoint identity independently."""
    nside, lmax = reference_sky["nside"], reference_sky["lmax"]
    alm, sky = reference_sky["alms"][0], reference_sky["maps"][0]
    info, theta, phi = geometry(nside)
    adjoint = ducc0.sht.adjoint_synthesis(map=sky[None], lmax=lmax, spin=0, nthreads=1, **info)[0]
    hp_alm = hp.map2alm(sky, lmax=lmax, iter=0)
    np.testing.assert_allclose(hp_alm, adjoint * (4 * np.pi / sky.size), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(hp_alm, direct_uniform_analysis(sky, lmax, theta, phi), rtol=1e-11, atol=1e-12)
    monopole = hp.map2alm(np.ones_like(sky), lmax=lmax, iter=0)
    np.testing.assert_allclose(monopole[0], np.sqrt(4 * np.pi), atol=1e-12)
    lhs = np.dot(direct_scalar_sum(alm, lmax, theta, phi), sky)
    weights = np.full(alm.size, 2.0)
    weights[:lmax + 1] = 1
    rhs = np.sum(weights * (alm.conj() * adjoint).real)
    np.testing.assert_allclose(lhs, rhs, rtol=1e-11, atol=1e-12)


def test_polarized_synthesis_and_analysis(reference_sky):
    """Compare T/E/B synthesis and uniform T/Q/U analysis across libraries."""
    nside, lmax = reference_sky["nside"], reference_sky["lmax"]
    alms, maps = reference_sky["alms"], reference_sky["maps"]
    info, _, _ = geometry(nside)
    t = ducc0.sht.synthesis(alm=alms[:1], spin=0, lmax=lmax, nthreads=1, **info)
    qu = ducc0.sht.synthesis(alm=alms[1:], spin=2, lmax=lmax, nthreads=1, **info)
    np.testing.assert_allclose(hp.alm2map(alms, nside, lmax=lmax), np.concatenate([t, qu]), rtol=1e-11, atol=1e-12)
    t_alm = ducc0.sht.adjoint_synthesis(map=maps[:1], spin=0, lmax=lmax, nthreads=1, **info)
    eb = ducc0.sht.adjoint_synthesis(map=maps[1:], spin=2, lmax=lmax, nthreads=1, **info)
    np.testing.assert_allclose(hp.map2alm(maps, lmax=lmax, iter=0), np.concatenate([t_alm, eb]) * (4 * np.pi / maps.shape[-1]), rtol=1e-11, atol=1e-12)


def test_spin_zero_sign_and_iteration_default(reference_sky):
    """Record spin-zero signs and the default three analysis iterations."""
    nside, lmax = reference_sky["nside"], reference_sky["lmax"]
    alms, maps = reference_sky["alms"][:2], reference_sky["maps"][:2]
    scalar = [hp.alm2map(alm, nside, lmax=lmax) for alm in alms]
    np.testing.assert_allclose(hp.alm2map_spin(alms, nside, 0, lmax), -np.asarray(scalar), atol=1e-12)
    scalar_alm = [hp.map2alm(sky, lmax=lmax, iter=0) for sky in maps]
    np.testing.assert_allclose(hp.map2alm_spin(maps, 0, lmax), -np.asarray(scalar_alm), atol=1e-12)
    np.testing.assert_array_equal(hp.map2alm(maps[0], lmax=lmax), hp.map2alm(maps[0], lmax=lmax, iter=3))


def test_mask_fill_and_no_mutation(reference_sky):
    """Distinguish UNSEEN-filled masks from NumPy's default mask fill value."""
    sky, mask, lmax = reference_sky["maps"][0], reference_sky["mask"], reference_sky["lmax"]
    original = sky.copy()
    zeroed = sky.copy()
    zeroed[mask] = 0
    unseen = sky.copy()
    unseen[mask] = hp.UNSEEN
    masked = np.ma.array(sky.copy(), mask=mask, fill_value=hp.UNSEEN)
    expected = hp.map2alm(zeroed, lmax=lmax, iter=0)
    np.testing.assert_allclose(hp.map2alm(unseen, lmax=lmax, iter=0), expected, atol=1e-12)
    np.testing.assert_allclose(hp.map2alm(masked, lmax=lmax, iter=0), expected, atol=1e-12)
    np.testing.assert_array_equal(sky, original)
    np.testing.assert_array_equal(masked.data, original)
    np.testing.assert_array_equal(unseen[mask], hp.UNSEEN)
    default_mask = np.ma.array(sky.copy(), mask=mask)
    default_result = hp.map2alm(default_mask, lmax=lmax, iter=0)
    np.testing.assert_allclose(default_result, hp.map2alm(default_mask.filled(), lmax=lmax, iter=0))
    assert np.max(np.abs(default_result - expected)) > 1


def test_invalid_mmax_and_shapes(reference_sky):
    """Record distinct invalid-order behavior and scalar versus list shapes."""
    nside, lmax = reference_sky["nside"], reference_sky["lmax"]
    alm, sky = reference_sky["alms"][0], reference_sky["maps"][0]
    expected = hp.alm2map(alm, nside, lmax=lmax)
    for mmax in (lmax + 1, -2):
        np.testing.assert_array_equal(hp.alm2map(alm, nside, lmax=lmax, mmax=mmax), expected)
        with pytest.raises(ValueError):
            hp.map2alm(sky, lmax=lmax, mmax=mmax, iter=0)
    with pytest.raises(TypeError):
        hp.alm2map([alm], nside, lmax=lmax)
    assert hp.map2alm([sky], lmax=lmax, iter=0).shape == alm.shape
    assert hp.alm2map(reference_sky["alms"], nside, lmax=lmax).shape == (3, sky.size)


@pytest.mark.parametrize("nside", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("band", ["zero", "one", "twon", "full"])
@pytest.mark.parametrize("order", ["zero", "half", "full"])
def test_scalar_reference_grid(nside, band, order):
    """Compare both scalar directions for RING sizes and truncated orders."""
    lmax = {"zero": 0, "one": 1, "twon": 2 * nside, "full": 3 * nside - 1}[band]
    mmax = {"zero": 0, "half": lmax // 2, "full": lmax}[order]
    rng = np.random.default_rng(1729)
    size = hp.Alm.getsize(lmax, mmax)
    alm = rng.standard_normal(size) + 1j * rng.standard_normal(size)
    alm[:lmax + 1] = alm[:lmax + 1].real
    sky = rng.standard_normal(hp.nside2npix(nside))
    info, _, _ = geometry(nside)
    kwargs = {"lmax": lmax, "mmax": mmax, "spin": 0, "nthreads": 1, **info}
    ducc_map = ducc0.sht.synthesis(alm=alm[None], **kwargs)[0]
    np.testing.assert_allclose(hp.alm2map(alm, nside, lmax=lmax, mmax=mmax), ducc_map, rtol=1e-11, atol=1e-12)
    ducc_alm = ducc0.sht.adjoint_synthesis(map=sky[None], **kwargs)[0] * (4 * np.pi / sky.size)
    np.testing.assert_allclose(hp.map2alm(sky, lmax=lmax, mmax=mmax, iter=0), ducc_alm, rtol=1e-11, atol=1e-12)
