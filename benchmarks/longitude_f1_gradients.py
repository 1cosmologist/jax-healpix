"""Compare F1 batched longitude execution and input-gradient buffers.

Uses the original complex-FFT path as the numerical control. Reported compiler
buffers are not peak live memory; full-map stage accuracy is checked separately
against DUCC by longitude.py.
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jax_healpix._longitude import map_to_modes, modes_to_map
from jax_timing import measure_jax


def main():
    """Compile and time both methods on identical batched input workloads."""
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

    def make_functions(method):
        """Build stage functions and real-valued losses for differentiation."""
        forward = lambda x: map_to_modes(x, nside, mmax, _fft_method=method)
        reverse = lambda x: modes_to_map(x, nside, _fft_method=method)
        forward_grad = jax.grad(lambda x: jnp.sum(jnp.abs(forward(x)) ** 2))
        reverse_grad = jax.grad(lambda x: jnp.sum(reverse(x) ** 2))
        return {"analysis": (forward, sky), "synthesis": (reverse, modes),
                "analysis_gradient": (forward_grad, sky),
                "synthesis_gradient": (reverse_grad, modes)}

    controls = make_functions("complex")
    expected = {name: np.asarray(jax.jit(function)(value))
                for name, (function, value) in controls.items()}
    results = {}
    for method in ("complex", "real"):
        for name, (function, value) in make_functions(method).items():
            results[f"{method}_{name}"] = measure_jax(
                function, (value,), expected[name], samples=args.samples)
    data = {"nside": nside, "mmax": mmax, "batch": args.batch,
            "samples": args.samples, "seed": 1729,
            "note": "Compiler buffers are not measured peak live memory.",
            "workloads": results}
    Path(args.output).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
