"""Benchmark composed scalar RING transforms against healpy in a fresh process.

The public variant uses the API; the other variants exercise private tuning
paths. All results are verified before timing.
"""

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import healpy as hp
import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jax_healpix import alm2map, map2alm
from jax_healpix._longitude import _make_phase_table
from jax_healpix.sphtfunc import _scalar_adjoint, _scalar_synthesis
from jax_timing import _timed, measure_jax
from layout import reference_times


def accuracy(actual, reference):
    """Check large-transform global budgets and retain basic error metrics."""
    actual, reference = np.asarray(actual), np.asarray(reference)
    error = np.abs(actual - reference)
    peak = float(np.max(np.abs(reference)))
    relative_l2 = float(np.linalg.norm(error) / np.linalg.norm(reference))
    maximum = float(np.max(error))
    if not np.all(np.isfinite(actual)) or relative_l2 > 1e-10 or maximum > 1e-9 * peak:
        raise AssertionError("composed transform failed global accuracy budgets")
    return {"relative_l2": relative_l2, "max_absolute": maximum,
            "reference_peak": peak, "worst_index": int(np.argmax(error))}


def main():
    """Measure both directions for a seeded input and selected private path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nside", type=int, required=True)
    parser.add_argument("--lmax", type=int)
    parser.add_argument("--mmax", type=int)
    parser.add_argument("--variant", choices=("control", "blocked", "phase", "public"), default="public")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    nside = args.nside
    lmax = 3 * nside - 1 if args.lmax is None else args.lmax
    mmax = lmax if args.mmax is None else args.mmax
    if nside < 1 or args.samples < 1 or lmax < 0 or not 0 <= mmax <= lmax:
        parser.error("invalid resolution, sample count or band limits")
    devices, backend_seconds = _timed(jax.devices)
    rng = np.random.default_rng(1729)
    size = hp.Alm.getsize(lmax, mmax)
    alm = rng.standard_normal(size) + 1j * rng.standard_normal(size)
    alm[:lmax + 1] = alm[:lmax + 1].real
    sky = rng.standard_normal(12 * nside**2)
    setup = None
    if args.variant == "phase":
        phase, elapsed = _timed(lambda: jax.block_until_ready(_make_phase_table(nside, mmax, np.float64)))
        phase_host = np.asarray(jax.device_get(phase))
        setup = {"first_setup_seconds": elapsed, "resident_bytes": int(phase_host.nbytes)}
        synthesis = lambda a, p: _scalar_synthesis(a, nside, lmax, mmax, phase_table=p)
        analysis = lambda x, p: (4 * np.pi / sky.size) * _scalar_adjoint(x, nside, lmax, mmax, phase_table=p)
        extra = (phase_host,)
    elif args.variant == "blocked":
        synthesis = lambda a: _scalar_synthesis(a, nside, lmax, mmax, order_block_size=128, scaling_fast_path=True)
        analysis = lambda x: (4 * np.pi / sky.size) * _scalar_adjoint(x, nside, lmax, mmax, order_block_size=128, scaling_fast_path=True)
        extra = ()
    elif args.variant == "control":
        synthesis = lambda a: _scalar_synthesis(a, nside, lmax, mmax)
        analysis = lambda x: (4 * np.pi / sky.size) * _scalar_adjoint(x, nside, lmax, mmax)
        extra = ()
    else:
        synthesis = lambda a: alm2map(a, nside, lmax, mmax)
        analysis = lambda x: map2alm(x, lmax, mmax, iter=0)
        extra = ()

    output = {"metadata": {"nside": nside, "lmax": lmax, "mmax": mmax,
              "variant": args.variant, "samples": args.samples, "seed": 1729,
              "python": sys.version, "jax": jax.__version__, "healpy": hp.__version__,
              "numpy": np.__version__, "platform": platform.platform(),
              "processor": platform.processor(), "backend": jax.default_backend(),
              "devices": [str(device) for device in devices], "backend_init_seconds": backend_seconds,
              "threads": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "XLA_FLAGS")},
              "limitations": "Actual JAX workers, compilation counts, peak live memory and GPU performance are unmeasured."},
              "phase_setup": setup, "workloads": {}}
    for name, function, value, reference in (
        ("alm2map", synthesis, alm, lambda: hp.alm2map(alm, nside, lmax=lmax, mmax=mmax)),
        ("map2alm", analysis, sky, lambda: hp.map2alm(sky, lmax=lmax, mmax=mmax, iter=0)),
    ):
        expected = reference()
        result = measure_jax(function, (value, *extra), expected, samples=args.samples,
                             rtol=1e-10, atol=1e-9 * float(np.max(np.abs(expected))),
                             diagnostics=accuracy)
        # Verify changed values after measuring compilation, using a compiled path.
        accuracy(jax.device_get(jax.jit(function)(0.73 * value, *extra)), 0.73 * expected)
        result["healpy"] = reference_times(reference, args.samples)
        result["warm_ratio_to_healpy"] = result["warm_execution"]["median_seconds"] / result["healpy"]["median_seconds"]
        result["host_to_host_ratio_to_healpy"] = result["host_to_host"]["median_seconds"] / result["healpy"]["median_seconds"]
        output["workloads"][name] = result
        Path(args.output).write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
