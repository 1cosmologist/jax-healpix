"""Compare batched F2 input gradients with and without a dynamic phase table.

The complex input-gradient convention is JAX's; both variants use the same
real-valued losses. Compiler-reported buffers are not peak live memory.
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jax_healpix._longitude import _make_phase_table, map_to_modes, modes_to_map
from jax_timing import measure_jax


def main():
    """Verify and time identical batched losses with both geometry variants."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nside", type=int, default=16)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.nside < 1 or args.batch < 1 or args.samples < 1:
        parser.error("nside, batch and samples must be positive")
    nside, mmax = args.nside, 3 * args.nside - 1
    rng = np.random.default_rng(1729)
    sky = rng.normal(size=(args.batch, 12 * nside**2))
    shape = (args.batch, 4 * nside - 1, mmax + 1)
    modes = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    plan = np.asarray(_make_phase_table(nside, mmax, np.float64))

    def functions(use_plan):
        """Build batched stages and input-gradient functions."""
        forward = lambda x, p: map_to_modes(x, nside, mmax, _phase_table=p if use_plan else None)
        reverse = lambda x, p: modes_to_map(x, nside, _phase_table=p if use_plan else None)
        forward_grad = jax.grad(lambda x, p: jnp.sum(jnp.abs(forward(x, p))**2), argnums=0)
        reverse_grad = jax.grad(lambda x, p: jnp.sum(reverse(x, p)**2), argnums=0)
        return {"analysis": (forward, sky), "synthesis": (reverse, modes),
                "analysis_gradient": (forward_grad, sky), "synthesis_gradient": (reverse_grad, modes)}

    expected = {name: np.asarray(jax.jit(function)(value, plan))
                for name, (function, value) in functions(False).items()}
    workloads = {}
    for variant, use_plan in (("control", False), ("plan", True)):
        for name, (function, value) in functions(use_plan).items():
            workloads[f"{variant}_{name}"] = measure_jax(
                function, (value, plan), expected[name], samples=args.samples)
    data = {"nside": nside, "mmax": mmax, "batch": args.batch, "seed": 1729,
            "samples": args.samples, "plan_bytes": int(plan.nbytes), "workloads": workloads}
    Path(args.output).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
