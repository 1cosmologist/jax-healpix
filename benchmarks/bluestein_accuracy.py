"""Diagnose strict and large-output error gates for a shifted Bluestein ring."""

import argparse
import json
from pathlib import Path

import ducc0
import jax
import jax.numpy as jnp
import numpy as np

from jax_healpix._bluestein import _bluestein_dft, _make_bluestein_plan
from jax_healpix._longitude import _map_to_modes_real, _modes_to_map


def errors(actual, expected):
    """Record both global budgets and the stricter elementwise failures."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    delta = np.abs(actual - expected)
    violations = delta > 1e-12 + 1e-11 * np.abs(expected)
    flat = int(np.argmax(delta))
    return {"relative_l2": float(np.linalg.norm(delta) / np.linalg.norm(expected)),
            "peak_scaled_max_abs": float(np.max(delta) / np.max(np.abs(expected))),
            "max_abs": float(np.max(delta)),
            "worst_index": [int(i) for i in np.unravel_index(flat, delta.shape)],
            "strict_violations": int(violations.sum()),
            "strict_violation_indices": np.flatnonzero(violations).tolist(),
            "strict_violation_errors": delta[violations].tolist()}


def main():
    """Compare candidate and control independently to DUCC and each other."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nphi", type=int, required=True)
    parser.add_argument("--padding", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.nphi < 1:
        parser.error("nphi must be positive")
    n, mmax, phi0 = args.nphi, 2 * args.nphi + 5, 0.17
    fft_length = args.padding * (1 << (2 * n - 2).bit_length())
    rng = np.random.default_rng(1729)
    sky = rng.normal(size=n)
    modes = rng.normal(size=mmax + 1) + 1j * rng.normal(size=mmax + 1)
    info = {"nphi": np.asarray([n], dtype=np.uint64), "phi0": np.asarray([phi0]),
            "ringstart": np.asarray([0], dtype=np.uint64)}
    chirp, kernel = _make_bluestein_plan(n, fft_length, np.float64)
    m = jnp.arange(mmax + 1)

    def forward(x, c, spectrum):
        """Apply Bluestein analysis and the unreduced ring phases."""
        return _bluestein_dft(x, c, spectrum)[m % n] * jnp.exp(-1j * phi0 * m)

    def reverse(x, c, spectrum):
        """Fold aliased signed orders before the inverse convolution."""
        phased = x * jnp.exp(1j * phi0 * m)
        phased = phased.at[0].set(phased[0].real)
        bins = jnp.zeros(n, dtype=phased.dtype).at[m % n].add(phased)
        bins = bins.at[(-m[1:]) % n].add(jnp.conj(phased[1:]))
        return _bluestein_dft(bins, c, spectrum, inverse=True).real

    candidate_modes = jax.jit(forward)(sky, chirp, kernel)
    exact_modes = jax.jit(lambda x: _map_to_modes_real(x[None], jnp.asarray([phi0]), mmax)[0])(sky)
    ref_modes = ducc0.sht.map2leg(map=sky[None], mmax=mmax, nthreads=1, **info)[0, 0]
    candidate_sky = jax.jit(reverse)(modes, chirp, kernel)
    exact_sky = jax.jit(lambda x: _modes_to_map(x[None], jnp.asarray([phi0]), n)[0])(modes)
    ref_sky = ducc0.sht.leg2map(leg=modes[None, None], nthreads=1, **info)[0]
    results = {}
    for name, candidate, control, reference in (("analysis", candidate_modes, exact_modes, ref_modes),
                                                 ("synthesis", candidate_sky, exact_sky, ref_sky)):
        results[name] = {"candidate_vs_ducc": errors(candidate, reference),
                         "control_vs_ducc": errors(control, reference),
                         "candidate_vs_control": errors(candidate, control)}
    data = {"nphi": n, "mmax": mmax, "fft_length": fft_length, "seed": 1729,
            "phi0": phi0, "precision": "float64", "results": results}
    Path(args.output).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
