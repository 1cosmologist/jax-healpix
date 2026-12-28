"""Verify and time one Bluestein ring against exact FFTs and DUCC stages."""

import argparse
import json
import os
import platform
from pathlib import Path

import ducc0
import jax
import jax.numpy as jnp
import numpy as np

from jax_healpix._bluestein import _bluestein_dft, _make_bluestein_plan
from jax_healpix._longitude import _map_to_modes_real, _modes_to_map
from jax_timing import _timed, measure_jax
from longitude import reference_times


def accuracy(actual, expected):
    """Report global errors and the worst order or pixel of one ring."""
    delta = np.abs(np.asarray(actual) - expected)
    norm, peak = np.linalg.norm(expected.ravel()), np.max(np.abs(expected))
    return {"relative_l2": float(np.linalg.norm(delta.ravel()) / norm),
            "peak_scaled_max_abs": float(np.max(delta) / peak),
            "max_abs": float(np.max(delta)),
            "worst_index": [int(i) for i in np.unravel_index(np.argmax(delta), delta.shape)],
            "abs_by_index": delta.tolist()}


def main():
    """Compare shifted, aliased ring analysis and synthesis independently."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nphi", type=int, required=True)
    parser.add_argument("--padding", type=int, choices=(1, 2), default=1)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.nphi < 1 or args.samples < 1 or args.threads < 1:
        parser.error("nphi, samples and threads must be positive")
    n, mmax, phi0 = args.nphi, 2 * args.nphi + 5, 0.17
    fft_length = args.padding * (1 << (2 * n - 2).bit_length())
    rng = np.random.default_rng(1729)
    sky = rng.normal(size=n)
    modes = rng.normal(size=mmax + 1) + 1j * rng.normal(size=mmax + 1)
    info = {"nphi": np.asarray([n], dtype=np.uint64), "phi0": np.asarray([phi0]),
            "ringstart": np.asarray([0], dtype=np.uint64)}
    jax.devices()
    plan, setup_seconds = _timed(lambda: jax.block_until_ready(_make_bluestein_plan(n, fft_length, np.float64)))
    chirp, kernel = jax.device_get(plan)
    plan_bytes = chirp.nbytes + kernel.nbytes

    def forward(x, c, spectrum):
        """Gather original-grid aliases and apply the original-order phase."""
        m = jnp.arange(mmax + 1)
        bins = _bluestein_dft(x, c, spectrum)
        return bins[m % n] * jnp.exp(-1j * phi0 * m)

    def reverse(x, c, spectrum):
        """Fold all signed orders into the original grid before synthesis."""
        m = jnp.arange(mmax + 1)
        phased = x * jnp.exp(1j * phi0 * m)
        phased = phased.at[0].set(phased[0].real)
        bins = jnp.zeros(n, dtype=x.dtype).at[m % n].add(phased)
        bins = bins.at[(-m[1:]) % n].add(jnp.conj(phased[1:]))
        return _bluestein_dft(bins, c, spectrum, inverse=True).real

    controls = {
        "analysis": (lambda x: _map_to_modes_real(x[None], jnp.asarray([phi0]), mmax)[0], sky,
                     lambda: ducc0.sht.map2leg(map=sky[None], mmax=mmax, nthreads=args.threads, **info)[0, 0]),
        "synthesis": (lambda x: _modes_to_map(x[None], jnp.asarray([phi0]), n)[0], modes,
                      lambda: ducc0.sht.leg2map(leg=modes[None, None], nthreads=args.threads, **info)[0]),
    }
    candidates = {"analysis": forward, "synthesis": reverse}
    workloads = {}
    for direction, (control, value, ref) in controls.items():
        expected = ref()
        for variant, function, arguments in (("exact", control, (value,)),
                                              ("bluestein", candidates[direction], (value, chirp, kernel))):
            try:
                result = measure_jax(function, arguments, expected, samples=args.samples, diagnostics=accuracy)
            except AssertionError:
                observed = np.asarray(jax.jit(function)(*arguments))
                details = accuracy(observed, expected)
                details.pop("abs_by_index")
                print(f"{variant}_{direction} accuracy: {details}", flush=True)
                raise
            result["ducc"] = reference_times(ref, args.samples)
            result["warm_ratio_to_ducc"] = result["warm_execution"]["median_seconds"] / result["ducc"]["median_seconds"]
            workloads[f"{variant}_{direction}"] = result
    data = {"metadata": {"nphi": n, "mmax": mmax, "fft_length": fft_length,
                         "samples": args.samples, "seed": 1729, "phase": phi0,
                         "jax": jax.__version__, "ducc": ducc0.__version__, "numpy": np.__version__,
                         "platform": platform.platform(), "backend": jax.default_backend(),
                         "devices": [str(device) for device in jax.devices()], "ducc_threads": args.threads,
                         "thread_environment": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "XLA_FLAGS")},
                         "note": "Compiler buffers are not peak live memory; actual JAX workers and compilation count are unmeasured."},
            "plan_setup_seconds": setup_seconds, "plan_bytes": int(plan_bytes), "workloads": workloads}
    Path(args.output).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
