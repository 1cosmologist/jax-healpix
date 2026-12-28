"""Compare step-08 RING coordinate conversions with healpy on the CPU.

Run in a fresh process with JAX x64 and the desired thread environment. Input
and output transfers, lowering, compilation, and warm timings are separate.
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
import jax_healpix as jhp
from jax_timing import measure_jax
from layout import reference_times


def main():
    """Validate each conversion and write timings and environment metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nside", type=int, default=256)
    parser.add_argument("--count", type=int, default=1_000_000)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(1729)
    theta = np.arccos(rng.uniform(-1, 1, args.count))
    phi = rng.uniform(0, 2 * np.pi, args.count)
    pixels = rng.integers(0, 12 * args.nside**2, args.count, dtype=np.int64)
    vectors = hp.ang2vec(theta, phi)
    if args.count == 1:
        theta, phi, pixels, vectors = theta[0], phi[0], pixels[0], vectors[0]
    x, y, z = np.moveaxis(vectors, -1, 0)
    cases = (
        ("ang2pix", lambda t, p: jhp.ang2pix(args.nside, t, p), (theta, phi), lambda: hp.ang2pix(args.nside, theta, phi)),
        ("pix2ang", lambda p: jhp.pix2ang(args.nside, p), (pixels,), lambda: hp.pix2ang(args.nside, pixels)),
        ("ang2vec", jhp.ang2vec, (theta, phi), lambda: hp.ang2vec(theta, phi)),
        ("vec2ang", jhp.vec2ang, (vectors,), lambda: hp.vec2ang(vectors)),
        ("pix2vec", lambda p: jhp.pix2vec(args.nside, p), (pixels,), lambda: hp.pix2vec(args.nside, pixels)),
        ("vec2pix", lambda x, y, z: jhp.vec2pix(args.nside, x, y, z), (x, y, z), lambda: hp.vec2pix(args.nside, x, y, z)),
    )
    records = {}
    for name, candidate, inputs, reference in cases:
        expected = reference()
        result = measure_jax(candidate, inputs, expected, samples=args.samples)
        result["healpy"] = reference_times(reference, args.samples)
        result["public_host_to_host"] = reference_times(lambda: jax.device_get(candidate(*inputs)), args.samples)
        result["warm_ratio_to_healpy"] = result["warm_execution"]["median_seconds"] / result["healpy"]["median_seconds"]
        result["host_to_host_ratio_to_healpy"] = result["host_to_host"]["median_seconds"] / result["healpy"]["median_seconds"]
        result["public_host_to_host_ratio_to_healpy"] = result["public_host_to_host"]["median_seconds"] / result["healpy"]["median_seconds"]
        records[name] = result
    metadata = {
        "nside": args.nside, "count": args.count, "samples": args.samples, "seed": 1729,
        "python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
        "jax": jax.__version__, "healpy": hp.__version__, "numpy": np.__version__,
        "backend": jax.default_backend(), "devices": [str(d) for d in jax.devices()],
        "threads": {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "XLA_FLAGS")},
        "note": "Actual JAX worker count, peak live memory, compilation count and GPU evidence are unavailable.",
    }
    Path(args.output).write_text(json.dumps({"metadata": metadata, "workloads": records}, indent=2) + "\n")


if __name__ == "__main__":
    main()
