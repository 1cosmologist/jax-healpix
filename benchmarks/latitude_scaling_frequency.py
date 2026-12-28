"""Count scale-recovery branches in a separate, instrumented diagnostic run."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp

import jax_healpix._latitude as latitude
from jax_healpix.sphtfunc import Alm


def main():
    """Count active degree steps without using these calls for timing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nside", type=int, required=True)
    parser.add_argument("--mmax", type=int)
    parser.add_argument("--order-block-size", type=int)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    lmax = 3 * args.nside - 1
    mmax = lmax if args.mmax is None else args.mmax
    if args.nside < 1 or not 0 <= mmax <= lmax or args.tile_size < 1:
        parser.error("invalid nside, mmax or tile size")
    if args.order_block_size is not None and args.order_block_size < 1:
        parser.error("order block size must be positive")
    counts = {"fast": 0, "fallback": 0}
    original = latitude._recover

    def record(unscaled, active):
        """Count one active scale-recovery decision on the host."""
        if bool(active):
            counts["fast" if bool(unscaled) else "fallback"] += 1

    def instrumented(values, exponent, active, fast_path):
        """Observe the exact predicate used by the production candidate."""
        unscaled = jnp.all(jnp.where(active, exponent == 0, True))
        jax.debug.callback(record, unscaled, jnp.any(active), ordered=True)
        return original(values, exponent, active, fast_path)

    # Host callbacks occur only in this diagnostic process, never in timings.
    latitude._recover = instrumented
    alm = jnp.zeros(Alm.getsize(lmax, mmax), dtype=jnp.complex128)
    function = jax.jit(lambda a: latitude.healpix_alm_to_modes(
        a, args.nside, lmax, mmax, tile_size=args.tile_size,
        order_block_size=args.order_block_size, scaling_fast_path=True))
    function(alm).block_until_ready()
    total = counts["fast"] + counts["fallback"]
    data = {"nside": args.nside, "lmax": lmax, "mmax": mmax,
            "tile_size": args.tile_size, "order_block_size": args.order_block_size,
            **counts, "fast_fraction": counts["fast"] / total if total else None,
            "note": "Instrumented branch counts, not benchmark timings; callbacks are absent from production calls."}
    Path(args.output).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
