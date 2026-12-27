"""Deterministic reference inputs shared by the HEALPix comparison tests."""

import numpy as np
import pytest


@pytest.fixture
def reference_sky():
    """Return a small RING sky and packed scalar and polarized coefficients."""
    hp = pytest.importorskip("healpy")
    nside, lmax = 2, 3
    rng = np.random.default_rng(1729)
    size = hp.Alm.getsize(lmax)
    alms = rng.standard_normal((3, size)) + 1j * rng.standard_normal((3, size))
    alms[:, : lmax + 1] = alms[:, : lmax + 1].real
    ell, _ = hp.Alm.getlm(lmax)
    alms[1:, ell < 2] = 0
    maps = rng.standard_normal((3, hp.nside2npix(nside)))
    mask = np.zeros(maps.shape[-1], dtype=bool)
    mask[[0, 11, 32]] = True
    return {"nside": nside, "lmax": lmax, "alms": alms, "maps": maps, "mask": mask}
