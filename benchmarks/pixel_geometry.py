"""Benchmark ordering, boundaries, neighbors, and interpolation against healpy."""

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
import jax_healpix as jhp
from jax_timing import measure_jax
from layout import reference_times


def main():
    """Check and time matching host inputs, retaining the raw samples."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nside", type=int, default=256)
    parser.add_argument("--count", type=int, default=100_000)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    nside = args.nside
    rng = np.random.default_rng(1729)
    pixels = rng.integers(0, 12*nside*nside, size=args.count, dtype=np.int64)
    theta = np.arccos(rng.uniform(-1, 1, args.count))
    phi = rng.uniform(0, 2*np.pi, args.count)
    if args.count == 1:
        pixels, theta, phi = pixels[0], theta[0], phi[0]
    x, y, face = hp.pix2xyf(nside, pixels)
    sky = rng.normal(size=12*nside*nside)
    cases = (
        ("ring2nest", lambda p: jhp.ring2nest(nside, p), (pixels,), lambda: hp.ring2nest(nside, pixels)),
        ("nest2ring", lambda p: jhp.nest2ring(nside, p), (pixels,), lambda: hp.nest2ring(nside, pixels)),
        ("pix2xyf", lambda p: jhp.pix2xyf(nside, p), (pixels,), lambda: hp.pix2xyf(nside, pixels)),
        ("xyf2pix", lambda x, y, f: jhp.xyf2pix(nside, x, y, f), (x, y, face), lambda: hp.xyf2pix(nside, x, y, face)),
        ("reorder", lambda m: jhp.reorder(m, r2n=True), (sky,), lambda: hp.reorder(sky, r2n=True)),
        ("boundaries", lambda p: jhp.boundaries(nside, p), (pixels,), lambda: hp.boundaries(nside, pixels)),
        ("neighbors", lambda p: jhp.get_all_neighbours(nside, p), (pixels,), lambda: hp.get_all_neighbours(nside, pixels)),
        ("interp_weights", lambda t, p: jhp.get_interp_weights(nside, t, p), (theta, phi), lambda: hp.get_interp_weights(nside, theta, phi)),
        ("interp_val", lambda m, t, p: jhp.get_interp_val(m, t, p), (sky, theta, phi), lambda: hp.get_interp_val(sky, theta, phi)),
        ("max_pixrad", lambda: jhp.max_pixrad(nside), (), lambda: hp.max_pixrad(nside)),
    )
    records = {}
    for name, candidate, inputs, reference in cases:
        result = measure_jax(candidate, inputs, reference(), samples=args.samples)
        result["healpy"] = reference_times(reference, args.samples)
        result["public_host_to_host"] = reference_times(lambda: jax.device_get(candidate(*inputs)), args.samples)
        result["warm_ratio_to_healpy"] = result["warm_execution"]["median_seconds"] / result["healpy"]["median_seconds"]
        result["public_host_to_host_ratio_to_healpy"] = result["public_host_to_host"]["median_seconds"] / result["healpy"]["median_seconds"]
        records[name] = result
    metadata = {"nside": nside, "count": args.count, "samples": args.samples, "seed": 1729,
                "python": sys.version, "platform": platform.platform(), "jax": jax.__version__,
                "healpy": hp.__version__, "numpy": np.__version__, "backend": jax.default_backend(),
                "devices": [str(d) for d in jax.devices()],
                "threads": {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "XLA_FLAGS")},
                "note": "Actual JAX worker count, peak live memory, compilation count and GPU evidence are unavailable."}
    Path(args.output).write_text(json.dumps({"metadata": metadata, "workloads": records}, indent=2) + "\n")


if __name__ == "__main__":
    main()
