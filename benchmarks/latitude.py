"""Verify and time scalar Legendre stages against DUCC on HEALPix rings."""

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import ducc0
import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jax_healpix._latitude import (
    alm_to_modes, healpix_alm_to_modes, healpix_modes_to_alm, modes_to_alm,
)
from jax_healpix.pixelfunc import ring_geometry
from jax_healpix.sphtfunc import Alm
from jax_timing import _timed, measure_jax
from longitude import reference_times


def error_summary(actual, expected, stage, lmax, mmax):
    """Report global error and its worst index against an independent result."""
    delta = np.abs(np.asarray(actual) - expected)
    norm = np.linalg.norm(expected.ravel())
    peak = np.max(np.abs(expected))
    result = {"relative_l2": float(np.linalg.norm(delta.ravel()) / norm),
            "peak_scaled_max_abs": float(np.max(delta) / peak),
            "max_abs": float(np.max(delta)),
            "worst_index": [int(i) for i in np.unravel_index(np.argmax(delta), delta.shape)]}
    if stage == "alm2leg":
        result["max_abs_by_ring"] = np.max(delta, axis=1).tolist()
        result["max_abs_by_order"] = np.max(delta, axis=0).tolist()
    else:
        by_degree = np.zeros(lmax + 1)
        by_order = []
        for m in range(mmax + 1):
            start = m * (2 * lmax + 1 - m) // 2 + m
            errors = delta[start:start + lmax - m + 1]
            by_degree[m:] = np.maximum(by_degree[m:], errors)
            by_order.append(float(np.max(errors)))
        result["max_abs_by_degree"] = by_degree.tolist()
        result["max_abs_by_order"] = by_order
    return result


def main():
    """Measure both verified directions and retain samples and machine details."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nside", type=int, required=True)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--mmax", type=int, help="maximum order (default: lmax)")
    parser.add_argument("--order-block-size", type=int, help="use the experimental order-block scan")
    parser.add_argument("--scaling-fast-path", action="store_true",
                        help="conditionally bypass exponent recovery for unscaled blocks")
    parser.add_argument("--path", choices=("general", "paired"), default="general",
                        help="select the arbitrary-angle or explicit HEALPix path")
    parser.add_argument("--theta-source", choices=("ducc", "project"), default="ducc",
                        help="use project angles for identical paired/general inputs")
    parser.add_argument("--accuracy-only", action="store_true",
                        help="one compiled check per stage; timings are not a benchmark")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if min(args.nside, args.samples, args.threads, args.tile_size) < 1:
        parser.error("all numeric arguments must be positive")
    if args.order_block_size is not None and args.order_block_size < 1:
        parser.error("order block size must be positive")
    if args.path == "paired" and args.theta_source != "project":
        parser.error("the paired path requires --theta-source project")
    nside = args.nside
    lmax = 3 * nside - 1
    mmax = lmax if args.mmax is None else args.mmax
    if not 0 <= mmax <= lmax:
        parser.error("mmax must be between zero and lmax")
    if args.theta_source == "ducc":
        theta, geometry_seconds = _timed(
            lambda: ducc0.healpix.Healpix_Base(nside, "RING").sht_info()["theta"])
    else:
        theta, geometry_seconds = _timed(lambda: np.asarray(ring_geometry(nside).theta))
    rng = np.random.default_rng(1729)
    size = Alm.getsize(lmax, mmax)
    alm = rng.standard_normal(size) + 1j * rng.standard_normal(size)
    modes = rng.standard_normal((theta.size, mmax + 1)) + 1j * rng.standard_normal((theta.size, mmax + 1))
    orders = np.arange(mmax + 1, dtype=np.int64)
    kwargs = dict(lmax=lmax, theta=theta, nthreads=args.threads, mval=orders,
                  mstart=orders * (2 * lmax + 1 - orders) // 2)
    if args.path == "general":
        synth = lambda a, t: alm_to_modes(a, t, lmax, mmax, tile_size=args.tile_size,
                                          order_block_size=args.order_block_size,
                                          scaling_fast_path=args.scaling_fast_path)
        transpose = lambda x, t: modes_to_alm(x, t, lmax, mmax, tile_size=args.tile_size,
                                               order_block_size=args.order_block_size,
                                               scaling_fast_path=args.scaling_fast_path)
        arguments = lambda value: (value, theta)
    else:
        synth = lambda a: healpix_alm_to_modes(a, nside, lmax, mmax, tile_size=args.tile_size,
                                               order_block_size=args.order_block_size,
                                               scaling_fast_path=args.scaling_fast_path)
        transpose = lambda x: healpix_modes_to_alm(x, nside, lmax, mmax, tile_size=args.tile_size,
                                                    order_block_size=args.order_block_size,
                                                    scaling_fast_path=args.scaling_fast_path)
        arguments = lambda value: (value,)
    stages = (
        ("alm2leg", alm, synth,
         lambda: ducc0.sht.alm2leg(alm=alm[None], **kwargs)[0]),
        ("leg2alm", modes, transpose,
         lambda: ducc0.sht.leg2alm(leg=modes[None], **kwargs)[0]),
    )
    workloads = {}
    data = {"metadata": {"nside": nside, "lmax": lmax, "mmax": mmax,
                         "samples": 1 if args.accuracy_only else args.samples,
                         "accuracy_only": args.accuracy_only, "tile_size": args.tile_size,
                         "path": args.path, "theta_source": args.theta_source,
                         "order_block_size": args.order_block_size,
                         "scaling_fast_path": args.scaling_fast_path,
                         "geometry_setup_seconds": geometry_seconds,
                         "python": sys.version, "platform": platform.platform(),
                         "processor": platform.processor(), "jax": jax.__version__,
                         "ducc": ducc0.__version__, "numpy": np.__version__,
                         "backend": jax.default_backend(), "devices": [str(d) for d in jax.devices()],
                         "ducc_threads": args.threads,
                         "thread_environment": {key: os.environ.get(key) for key in
                                                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "XLA_FLAGS")},
                         "input_bytes": {"alm": alm.nbytes, "modes": modes.nbytes, "theta": theta.nbytes},
                         "note": "Peak live memory, actual JAX worker count, compilation count and GPU are unmeasured. Stage timings do not represent end-to-end healpy."},
            "complete": False, "workloads": workloads}
    for name, value, candidate, reference in stages:
        expected, reference_seconds = _timed(reference)
        if args.accuracy_only:
            device_args = jax.block_until_ready(jax.tree.map(jax.device_put, arguments(value)))
            lowered, lowering_seconds = _timed(lambda: jax.jit(candidate).lower(*device_args))
            compiled, compilation_seconds = _timed(lowered.compile)
            actual, execution_seconds = _timed(lambda: compiled(*device_args).block_until_ready())
            actual = np.asarray(actual)
            result = {"lowering_seconds": lowering_seconds, "compilation_seconds": compilation_seconds,
                      "first_execution_seconds": execution_seconds,
                      "ducc_first_seconds": reference_seconds}
        else:
            result = measure_jax(candidate, arguments(value), expected, samples=args.samples,
                                 rtol=1e-9, atol=1e-11)
            device_args = jax.block_until_ready(jax.tree.map(jax.device_put, arguments(value)))
            compiled = jax.jit(candidate).lower(*device_args).compile()
            actual = np.asarray(compiled(*device_args).block_until_ready())
        memory = compiled.memory_analysis()
        result["compiled_memory_bytes"] = None if memory is None else {
            key: getattr(memory, key) for key in ("argument_size_in_bytes", "output_size_in_bytes",
                                                  "alias_size_in_bytes", "temp_size_in_bytes",
                                                  "generated_code_size_in_bytes")}
        errors = error_summary(actual, expected, name, lmax, mmax)
        if errors["relative_l2"] > 1e-10 or errors["peak_scaled_max_abs"] > 1e-9:
            raise ValueError(f"{name} accuracy budget failed: {errors}")
        result["accuracy"] = errors
        if not args.accuracy_only:
            result["ducc"] = reference_times(reference, args.samples)
            result["warm_ratio_to_ducc"] = result["warm_execution"]["median_seconds"] / result["ducc"]["median_seconds"]
            result["host_to_host_ratio_to_ducc"] = result["host_to_host"]["median_seconds"] / result["ducc"]["median_seconds"]
        workloads[name] = result
        Path(args.output).write_text(json.dumps(data, indent=2) + "\n")
        print(f"{name} complete", flush=True)
    data["complete"] = True
    Path(args.output).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
