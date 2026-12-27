"""Time verified longitude transforms against DUCC for full maps and regions.

Regional wrappers use the same equal-length FFT kernels and scatter layout as
the implementation, but receive compact region-only inputs. The measurements
are diagnostic stage timings, not end-to-end healpy performance claims.
"""

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import ducc0
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jax_healpix._longitude import _map_to_modes, _modes_to_map, map_to_modes, modes_to_map
from jax_timing import _summary, _timed, measure_jax


def reference_times(function, samples):
    """Measure the reference on host arrays after three warmups."""
    _, first = _timed(function)
    for _ in range(3):
        function()
    result = _summary([_timed(function)[1] for _ in range(samples)])
    result["first_seconds"] = first
    return result


def region(nside, name, mmax):
    """Build compact DUCC geometry and corresponding JAX region callables."""
    full = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
    if name == "equator":
        selected = np.arange(nside - 1, 3 * nside)
    else:
        selected = np.r_[np.arange(nside - 1), np.arange(3 * nside, 4 * nside - 1)]
    lengths = full["nphi"][selected].astype(np.uint64)
    phi0 = full["phi0"][selected]
    starts = np.r_[0, np.cumsum(lengths[:-1], dtype=np.uint64)].astype(np.uint64)
    count, npix = len(selected), int(lengths.sum())
    if name == "equator":
        groups = [(tuple(range(count)), (0,), int(lengths[0]))]
    else:
        groups = [((r, count - 1 - r), (int(starts[r]), int(starts[count - 1 - r])), int(lengths[r]))
                  for r in range(nside - 1)]
    angles = jnp.asarray(phi0)

    def forward(sky):
        """Apply the production ring kernels to the compact region."""
        output = jnp.zeros((count, mmax + 1), dtype=jnp.complex128)
        for indices, positions, length in groups:
            if len(positions) == 1:
                rings = sky.reshape((count, length))
            else:
                rings = jnp.stack([sky[start:start + length] for start in positions])
            ix = jnp.asarray(indices)
            output = output.at[ix].set(_map_to_modes(rings, angles[ix], mmax))
        return output

    def reverse(modes):
        """Synthesize the compact region using the production ring kernels."""
        output = jnp.zeros(npix, dtype=jnp.float64)
        for indices, positions, length in groups:
            ix = jnp.asarray(indices)
            rings = _modes_to_map(modes[ix], angles[ix], length)
            if len(positions) == 1:
                output = rings.reshape((npix,))
            else:
                for i, start in enumerate(positions):
                    output = output.at[start:start + length].set(rings[i])
        return output

    return {"nphi": lengths, "phi0": phi0, "ringstart": starts}, forward, reverse, npix, count


def main():
    """Verify each direction and save synchronized timing samples and metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nside", type=int, required=True)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.nside < 2 or args.samples < 1 or args.threads < 1:
        parser.error("nside must be at least 2; samples and threads must be positive")
    nside, mmax = args.nside, 3 * args.nside - 1
    rng = np.random.default_rng(1729)
    workloads = {}
    for name in ("equator", "caps", "full"):
        if name == "full":
            base = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
            info = {key: base[key] for key in ("nphi", "phi0", "ringstart")}
            count, npix = 4 * nside - 1, 12 * nside**2
            forward = lambda x: map_to_modes(x, nside, mmax)
            reverse = lambda x: modes_to_map(x, nside)
        else:
            info, forward, reverse, npix, count = region(nside, name, mmax)
        sky = rng.standard_normal(npix)
        modes = rng.standard_normal((count, mmax + 1)) + 1j * rng.standard_normal((count, mmax + 1))
        ref_forward = lambda: ducc0.sht.map2leg(map=sky[None], mmax=mmax, nthreads=args.threads, **info)[0]
        ref_reverse = lambda: ducc0.sht.leg2map(leg=modes[None], nthreads=args.threads, **info)[0]
        for direction, candidate, value, reference in (("map2leg", forward, sky, ref_forward),
                                                       ("leg2map", reverse, modes, ref_reverse)):
            expected = reference()
            result = measure_jax(candidate, (value,), expected, samples=args.samples)
            result["ducc"] = reference_times(reference, args.samples)
            result["warm_ratio_to_ducc"] = result["warm_execution"]["median_seconds"] / result["ducc"]["median_seconds"]
            result["host_to_host_ratio_to_ducc"] = result["host_to_host"]["median_seconds"] / result["ducc"]["median_seconds"]
            workloads[f"{name}_{direction}"] = result
    data = {"metadata": {"nside": nside, "mmax": mmax, "samples": args.samples,
                         "python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
                         "jax": jax.__version__, "ducc": ducc0.__version__, "numpy": np.__version__,
                         "backend": jax.default_backend(), "devices": [str(device) for device in jax.devices()],
                         "ducc_threads": args.threads, "thread_environment": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "XLA_FLAGS")},
                         "note": "Regional wrappers isolate all equatorial rings or both caps; full uses production operators. Actual JAX worker count, compilation count, per-call peak live memory and GPU are unmeasured."},
            "workloads": workloads}
    Path(args.output).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
