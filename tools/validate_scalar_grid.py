"""Run the step-04 scalar validation grid for one NSIDE in a fresh process."""

import argparse
import json
import sys
from pathlib import Path

import healpy as hp
import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import jax_healpix as jhp


def errors(actual, expected):
    """Apply the small-case error budget and return diagnostic errors."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
    delta = np.abs(actual - expected)
    return {"max_absolute": float(delta.max()),
            "relative_l2": float(np.linalg.norm(delta) / np.linalg.norm(expected))}


def main():
    """Compare both compiled directions for the prescribed L and M grid."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nside", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    nside = args.nside
    if nside not in (1, 2, 4, 5, 8, 16):
        parser.error("choose NSIDE 1, 2, 4, 5, 8 or 16")
    rng = np.random.default_rng(1729)
    results = []
    for lmax in sorted({0, 1, 2 * nside, 3 * nside - 1}):
        for mmax in sorted({0, lmax // 2, lmax}):
            size = hp.Alm.getsize(lmax, mmax)
            alm = rng.normal(size=size) + 1j * rng.normal(size=size)
            alm[:lmax + 1] = alm[:lmax + 1].real
            sky = rng.normal(size=12 * nside**2)
            synthesis = jax.jit(lambda value: jhp.alm2map(value, nside, lmax, mmax))
            analysis = jax.jit(lambda value: jhp.map2alm(value, lmax, mmax, iter=0))
            expected_map = hp.alm2map(alm, nside, lmax, mmax)
            expected_alm = hp.map2alm(sky, lmax, mmax, iter=0)
            results.append({"lmax": lmax, "mmax": mmax,
                            "alm2map": errors(synthesis(alm), expected_map),
                            "map2alm": errors(analysis(sky), expected_alm)})
            # Avoid retaining an executable for every grid point.
            jax.clear_caches()
    args.output.write_text(json.dumps({"nside": nside, "seed": 1729,
                                       "jax": jax.__version__, "healpy": hp.__version__,
                                       "devices": [str(device) for device in jax.devices()],
                                       "cases": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
