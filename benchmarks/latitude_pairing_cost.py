"""Measure one hemisphere scan with and without parity reconstruction."""

import argparse
import json
from pathlib import Path

import ducc0
import jax
import jax.numpy as jnp
import numpy as np

from jax_healpix._latitude import _tile
from jax_healpix.pixelfunc import ring_geometry
from jax_healpix.sphtfunc import Alm
from jax_timing import measure_jax


def main():
    """Compare synchronized tile calls on identical data and recurrence rings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nside", type=int, default=128)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.nside < 1 or args.samples < 1:
        parser.error("nside and samples must be positive")
    nside, lmax = args.nside, 3 * args.nside - 1
    theta = np.asarray(ring_geometry(nside).theta)
    north = theta[:2 * nside]
    rng = np.random.default_rng(1729)
    alm = rng.standard_normal(Alm.getsize(lmax, lmax)) + 1j * rng.standard_normal(Alm.getsize(lmax, lmax))
    reference = ducc0.sht.alm2leg(alm=alm[None], theta=theta, lmax=lmax, nthreads=1)[0]

    def single(a, t):
        """Scan the northern hemisphere and equator into one accumulator."""
        return _tile(t, a, lmax, lmax, True)

    def paired(a, t):
        """Scan the same rings into parity accumulators and reconstruct both halves."""
        even, odd = _tile(t, a, lmax, lmax, True, paired=True)
        return jnp.concatenate((even[:-1] + odd[:-1], even[-1:],
                                (even[:-1] - odd[:-1])[::-1]), axis=0)

    results = {}
    for name, function, expected in (("single_north", single, reference[:2 * nside]),
                                      ("paired_full", paired, reference)):
        results[name] = measure_jax(function, (alm, north), expected, samples=args.samples,
                                    rtol=1e-9, atol=1e-11)
        args_device = jax.block_until_ready(jax.tree.map(jax.device_put, (alm, north)))
        memory = jax.jit(function).lower(*args_device).compile().memory_analysis()
        results[name]["compiled_temporary_bytes"] = None if memory is None else memory.temp_size_in_bytes
    data = {"nside": nside, "lmax": lmax, "recurrence_rings": len(north), "seed": 1729,
            "note": "Paired timing adds a parity accumulator and full-ring reconstruction; the difference is a combined diagnostic, not an exclusive kernel attribution.",
            "workloads": results}
    Path(args.output).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
