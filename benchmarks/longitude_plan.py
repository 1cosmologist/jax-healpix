"""Time reusable longitude phase tables against on-demand geometry and DUCC.

Use a separate process per variant. Times include the full unweighted stage,
not an end-to-end healpy transform. The plan is a dynamic device argument.
"""

import argparse
import json
import os
import platform
from pathlib import Path

import ducc0
import jax
import numpy as np

from jax_healpix._longitude import _make_phase_table, map_to_modes, modes_to_map
from jax_timing import _timed, measure_jax
from longitude import accuracy_summary, reference_times


def main():
    """Measure setup and each verified full-map direction for one variant."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nside", type=int, required=True)
    parser.add_argument("--mmax", type=int)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--variant", choices=("control", "plan"), required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.nside < 1 or args.samples < 1 or args.threads < 1 or (args.mmax is not None and args.mmax < 0):
        parser.error("nside, samples and threads must be positive and mmax nonnegative")
    nside = args.nside
    mmax = 3 * nside - 1 if args.mmax is None else args.mmax
    devices, backend_seconds = _timed(jax.devices)
    rng = np.random.default_rng(1729)
    sky = rng.standard_normal(12 * nside**2)
    shape = (4 * nside - 1, mmax + 1)
    modes = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    info = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
    info = {key: info[key] for key in ("nphi", "phi0", "ringstart")}

    setup = None
    if args.variant == "plan":
        plan, setup_seconds = _timed(lambda: jax.block_until_ready(_make_phase_table(nside, mmax, sky.dtype)))
        host_plan, host_seconds = _timed(lambda: np.asarray(jax.device_get(plan)))
        _, transfer_seconds = _timed(lambda: jax.block_until_ready(jax.device_put(host_plan)))
        setup = {"first_setup_seconds": setup_seconds, "device_to_host_seconds": host_seconds,
                 "host_to_device_seconds": transfer_seconds, "resident_bytes": int(host_plan.nbytes)}
        forward = lambda x, p: map_to_modes(x, nside, mmax, _phase_table=p)
        reverse = lambda x, p: modes_to_map(x, nside, _phase_table=p)
    else:
        forward = lambda x: map_to_modes(x, nside, mmax)
        reverse = lambda x: modes_to_map(x, nside)

    workloads = {}
    for direction, candidate, value, reference in (
        ("map2leg", forward, sky, lambda: ducc0.sht.map2leg(map=sky[None], mmax=mmax, nthreads=args.threads, **info)[0]),
        ("leg2map", reverse, modes, lambda: ducc0.sht.leg2map(leg=modes[None], nthreads=args.threads, **info)[0]),
    ):
        expected = reference()
        host_args = (value, host_plan) if args.variant == "plan" else (value,)
        result = measure_jax(candidate, host_args, expected, samples=args.samples,
                             diagnostics=lambda actual, ref: accuracy_summary(actual, ref, info, direction))
        result["ducc"] = reference_times(reference, args.samples)
        result["warm_ratio_to_ducc"] = result["warm_execution"]["median_seconds"] / result["ducc"]["median_seconds"]
        workloads[direction] = result
    data = {"metadata": {"nside": nside, "mmax": mmax, "samples": args.samples,
                         "variant": args.variant, "seed": 1729, "jax": jax.__version__,
                         "ducc": ducc0.__version__, "numpy": np.__version__,
                         "platform": platform.platform(), "backend": jax.default_backend(),
                         "devices": [str(device) for device in devices], "backend_init_seconds": backend_seconds,
                         "ducc_threads": args.threads,
                         "thread_environment": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "XLA_FLAGS")},
                         "note": "Compiler buffers are not peak live memory; actual JAX workers and compilation count are unmeasured."},
            "plan_setup": setup, "workloads": workloads}
    Path(args.output).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
