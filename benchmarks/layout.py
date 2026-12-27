"""Benchmark verified step-01 vector kernels against healpy on the CPU.

Run in a fresh process with the documented thread environment; the output
contains raw timings and the limitations of available memory instrumentation.
"""

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import healpy as hp
import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jax_healpix import Alm, ringinfo
from jax_timing import measure_jax


def timed(function):
    """Return the result and wall-clock seconds of one synchronous call."""
    start = time.perf_counter_ns()
    result = function()
    return result, (time.perf_counter_ns() - start) * 1e-9


def reference_times(function, samples):
    """Measure host-resident healpy after three warmups."""
    _, first = timed(function)
    for _ in range(3):
        function()
    raw = [timed(function)[1] for _ in range(samples)]
    return {"first_seconds": first, "samples_seconds": raw,
            "median_seconds": statistics.median(raw), "p95_seconds": float(np.percentile(raw, 95))}


def check_output(actual, expected):
    """Verify eager output, including integer values, shapes and dtypes."""
    if jax.tree.structure(actual) != jax.tree.structure(expected):
        raise AssertionError("candidate and reference output structures differ")
    for value, reference in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        value, reference = np.asarray(value), np.asarray(reference)
        if value.shape != reference.shape or value.dtype != reference.dtype:
            raise AssertionError("candidate and reference output shape or dtype differs")
        if np.issubdtype(reference.dtype, np.inexact):
            np.testing.assert_allclose(value, reference, rtol=1e-11, atol=1e-12)
        else:
            np.testing.assert_array_equal(value, reference)


def main():
    """Validate outputs and write reproducible timing and environment data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nside", type=int, default=256)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--case", choices=("getidx", "getlm", "ringinfo"), action="append")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    nside, lmax = args.nside, 3 * args.nside - 1
    indices = np.arange(hp.Alm.getsize(lmax), dtype=np.int64)
    ell, order = hp.Alm.getlm(lmax, indices)
    rings = np.arange(1, 4*nside, dtype=np.int64)
    workloads = [
        ("getidx", lambda l, m: Alm.getidx(lmax, l, m), (ell, order), lambda: hp.Alm.getidx(lmax, ell, order)),
        ("getlm", lambda i: Alm.getlm(lmax, i), (indices,), lambda: hp.Alm.getlm(lmax, indices)),
        ("ringinfo", lambda r: ringinfo(nside, r), (rings,), lambda: hp.ringinfo(nside, rings)),
    ]
    _, backend_init_seconds = timed(jax.devices)
    records = {}
    for name, candidate, inputs, reference in workloads:
        if args.case and name not in args.case:
            continue
        expected = reference()
        first, first_seconds = timed(lambda: jax.block_until_ready(candidate(*inputs)))
        check_output(first, expected)
        result = measure_jax(candidate, inputs, expected, samples=args.samples)
        result["first_public_call_seconds"] = first_seconds
        result["healpy"] = reference_times(reference, args.samples)
        result["candidate_eager"] = reference_times(lambda: jax.block_until_ready(candidate(*inputs)), args.samples)
        result["public_host_to_host"] = reference_times(lambda: jax.device_get(candidate(*inputs)), args.samples)
        result["public_host_to_host_ratio_to_healpy"] = result["public_host_to_host"]["median_seconds"] / result["healpy"]["median_seconds"]
        result["eager_ratio_to_healpy"] = result["candidate_eager"]["median_seconds"] / result["healpy"]["median_seconds"]
        result["elements"] = len(inputs[0])
        result["warm_ratio_to_healpy"] = result["warm_execution"]["median_seconds"] / result["healpy"]["median_seconds"]
        result["host_to_host_ratio_to_healpy"] = result["host_to_host"]["median_seconds"] / result["healpy"]["median_seconds"]
        records[name] = result
    data = {
        "metadata": {"nside": nside, "lmax": lmax, "mmax": lmax, "samples": args.samples,
                     "python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
                     "jax": jax.__version__, "healpy": hp.__version__, "numpy": np.__version__,
                     "backend_initialization_seconds": backend_init_seconds,
                     "backend": jax.default_backend(), "devices": [str(d) for d in jax.devices()],
                     "threads": {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "XLA_FLAGS")},
                     "note": "CPU thread environment is recorded but JAX worker count and tuning are unqualified; peak live memory, actual compilation count and GPU evidence are unavailable."},
        "workloads": records,
    }
    Path(args.output).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
