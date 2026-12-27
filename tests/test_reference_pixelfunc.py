"""Reference checks for geometry and packed-alm metadata used by step 01."""

import numpy as np
import pytest

hp = pytest.importorskip("healpy")
ducc0 = pytest.importorskip("ducc0")


@pytest.mark.parametrize("nside", [1, 2, 4, 8, 16])
def test_ring_descriptors_against_ducc(nside):
    """Check one-based public rings against DUCC's zero-based RING layout."""
    info = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
    rings = np.arange(1, 4 * nside)
    lengths = info["nphi"].astype(int)
    starts, hp_lengths, costheta, sintheta, shifted = hp.ringinfo(nside, rings)
    np.testing.assert_array_equal(starts, info["ringstart"])
    np.testing.assert_array_equal(hp_lengths, lengths)
    np.testing.assert_allclose(costheta, np.cos(info["theta"]), atol=1e-15)
    np.testing.assert_allclose(sintheta, np.sin(info["theta"]), atol=1e-15)
    np.testing.assert_allclose(info["phi0"], np.where(shifted, np.pi / lengths, 0), atol=1e-15)
    np.testing.assert_array_equal(hp.pix2ring(nside, np.arange(12 * nside**2)), np.repeat(rings, lengths))
    assert hp.isnsideok(nside)
    assert hp.isnsideok(nside, nest=True) == (nside & (nside - 1) == 0)


@pytest.mark.parametrize("lmax", [0, 1, 2, 5, 16])
def test_alm_packing_and_truncation(lmax):
    """Exhaust small packed modes and truncated sizes against the formulas."""
    for mmax in range(lmax + 1):
        assert hp.Alm.getsize(lmax, mmax) == (mmax + 1) * (2 * lmax + 2 - mmax) // 2
        indices = []
        for m in range(mmax + 1):
            for ell in range(m, lmax + 1):
                index = m * (2 * lmax + 1 - m) // 2 + ell
                assert hp.Alm.getidx(lmax, ell, m) == index
                assert hp.Alm.getlm(lmax, index) == (ell, m)
                indices.append(index)
        np.testing.assert_array_equal(indices, np.arange(len(indices)))


def test_alm_index_above_32_bits():
    """Check metadata-only alm indices without allocating a large alm array."""
    lmax, ell, m = 100_000, 90_000, 80_000
    expected = m * (2 * lmax + 1 - m) // 2 + ell
    assert expected > 2**32
    assert hp.Alm.getidx(lmax, ell, m) == expected
    assert hp.Alm.getlm(lmax, expected) == (ell, m)


def test_size_helper_edge_cases():
    """Record reference validity and default behavior at unusual inputs."""
    assert hp.nside2npix(-2) == 48
    assert hp.isnpixok(0)
    assert hp.npix2nside(0) == 0
    assert not hp.isnsideok(0)
    with pytest.raises(ValueError):
        hp.npix2nside(13)
    with pytest.raises(ValueError):
        hp.nside2order(0)
    assert hp.Alm.getsize(3, -2) == hp.Alm.getsize(3, 4) == hp.Alm.getsize(3)
    with pytest.raises(AssertionError):
        hp.Alm.getlm(3, hp.Alm.getsize(3))


def test_resize_alm_shared_modes_and_mutation():
    """Only shared packed modes survive and the input remains unchanged."""
    lmax, mmax, new_lmax, new_mmax = 5, 3, 3, 2
    original = np.arange(hp.Alm.getsize(lmax, mmax), dtype=np.complex128)
    before = original.copy()
    result = hp.resize_alm(original, lmax, mmax, new_lmax, new_mmax)
    for m in range(new_mmax + 1):
        for ell in range(m, new_lmax + 1):
            assert result[hp.Alm.getidx(new_lmax, ell, m)] == original[hp.Alm.getidx(lmax, ell, m)]
    np.testing.assert_array_equal(original, before)
    assert isinstance(hp.resize_alm([original, original], lmax, mmax, new_lmax, new_mmax), list)
    with pytest.raises(ValueError):
        hp.resize_alm(original[:-1], lmax, mmax, new_lmax, new_mmax)
