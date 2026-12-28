"""Inspect gradient buffers and compare a linear-input adjoint with rematerialization."""

import argparse
import json
import os
import platform
import resource
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jax_healpix._latitude import alm_to_modes, healpix_alm_to_modes, healpix_modes_to_alm
from jax_healpix.pixelfunc import ring_geometry
from jax_healpix.sphtfunc import Alm
from jax_timing import _summary, _timed


def main():
    """Check gradient results and save compiler buffer sizes for one NSIDE."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nside", type=int, required=True)
    parser.add_argument("--order-block-size", type=int, default=128)
    parser.add_argument("--samples", type=int, default=0,
                        help="collect synchronized warm and host-to-host samples")
    parser.add_argument("--compile-only", action="store_true",
                        help="inspect buffers without executing the gradients")
    parser.add_argument("--hlo-dir", help="save optimized HLO for each workload")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.nside < 1 or args.order_block_size < 1 or args.samples < 0:
        parser.error("nside and block size must be positive and samples nonnegative")
    if args.compile_only and args.samples:
        parser.error("compile-only cannot collect timing samples")
    hlo_dir = Path(args.hlo_dir) if args.hlo_dir else None
    if hlo_dir is not None:
        hlo_dir.mkdir(parents=True, exist_ok=True)
    nside, lmax = args.nside, 3 * args.nside - 1
    theta = np.asarray(ring_geometry(nside).theta)
    rng = np.random.default_rng(1729)
    alm = rng.standard_normal(Alm.getsize(lmax, lmax)) + 1j * rng.standard_normal(Alm.getsize(lmax, lmax))
    modes = rng.standard_normal((theta.size, lmax + 1)) + 1j * rng.standard_normal((theta.size, lmax + 1))
    alm, modes, theta = jax.block_until_ready(jax.tree.map(jax.device_put, (alm, modes, theta)))
    width = args.order_block_size

    def synth(value):
        """Use the tested paired, blocked and conditional-scaling path."""
        return healpix_alm_to_modes(value, nside, lmax, lmax,
                                   order_block_size=width, scaling_fast_path=True)

    def direct_loss(value, cotangent):
        """A real linear loss whose input gradient is the complex adjoint."""
        return jnp.real(jnp.vdot(cotangent, synth(value)))

    def remat_loss(value, cotangent):
        """Rematerialize the whole synthesis when differentiating the input."""
        return jnp.real(jnp.vdot(cotangent, jax.checkpoint(synth)(value)))

    def explicit_transpose(value, cotangent):
        """Use the already validated transpose in JAX's complex convention."""
        del value
        return jnp.conj(healpix_modes_to_alm(cotangent, nside, lmax, lmax,
                                             order_block_size=width, scaling_fast_path=True))

    def theta_loss(angles, value, cotangent):
        """Preserve independently variable angles on the general path."""
        output = alm_to_modes(value, angles, lmax, lmax, order_block_size=width,
                              scaling_fast_path=True)
        return jnp.real(jnp.vdot(cotangent, output))

    cases = (("input_transpose", explicit_transpose, (alm, modes)),
             ("input_autodiff", jax.grad(direct_loss, argnums=0), (alm, modes)),
             ("input_checkpoint", jax.grad(remat_loss, argnums=0), (alm, modes)),
             ("theta_autodiff", jax.grad(theta_loss, argnums=0), (theta, alm, modes)))
    results, values = {}, {}
    for name, function, inputs in cases:
        lowered, lowering = _timed(lambda: jax.jit(function).lower(*inputs))
        compiled, compilation = _timed(lowered.compile)
        if hlo_dir is not None:
            (hlo_dir / f"{name}.optimized_hlo.txt").write_text(compiled.as_text())
        execution = None
        if not args.compile_only:
            actual, execution = _timed(lambda: compiled(*inputs).block_until_ready())
            values[name] = np.asarray(actual)
            if not np.isfinite(values[name]).all():
                raise ValueError(f"nonfinite result for {name}")
            if name in ("input_autodiff", "input_checkpoint"):
                np.testing.assert_allclose(values[name], values["input_transpose"], rtol=1e-10, atol=1e-11)
            if name == "theta_autodiff":
                direction = jax.device_put(rng.standard_normal(theta.shape))
                _, tangent = jax.jvp(lambda t: theta_loss(t, alm, modes), (theta,), (direction,))
                directional = jnp.vdot(jnp.asarray(values[name]), direction)
                np.testing.assert_allclose(directional, tangent, rtol=1e-9, atol=1e-9)
                if nside <= 16:
                    eps = 1e-5
                    difference = (theta_loss(theta + eps * direction, alm, modes) -
                                  theta_loss(theta - eps * direction, alm, modes)) / (2 * eps)
                    np.testing.assert_allclose(directional, difference, rtol=1e-7, atol=1e-7)
        memory = compiled.memory_analysis()
        results[name] = {"lowering_seconds": lowering, "compilation_seconds": compilation,
                         "single_execution_seconds": execution,
                         "compiled_memory_bytes": None if memory is None else {
                             key: getattr(memory, key) for key in
                             ("argument_size_in_bytes", "output_size_in_bytes", "alias_size_in_bytes",
                              "temp_size_in_bytes", "generated_code_size_in_bytes")}}
        if args.samples:
            host_inputs = jax.device_get(inputs)

            def execute():
                """Synchronize a call using resident inputs."""
                return compiled(*inputs).block_until_ready()

            def host_to_host():
                """Include input and output transfers for one compiled call."""
                return jax.device_get(compiled(*jax.tree.map(jax.device_put, host_inputs)))

            for _ in range(3):
                execute()
                host_to_host()
            results[name]["warm_execution"] = _summary([_timed(execute)[1] for _ in range(args.samples)])
            results[name]["host_to_host"] = _summary([_timed(host_to_host)[1] for _ in range(args.samples)])
    results["theta_autodiff"]["jvp_checked"] = not args.compile_only
    results["theta_autodiff"]["directional_difference_checked"] = not args.compile_only and nside <= 16
    data = {"nside": nside, "lmax": lmax, "mmax": lmax, "order_block_size": width,
            "seed": 1729, "samples": args.samples, "compile_only": args.compile_only,
            "jax": jax.__version__, "numpy": np.__version__,
            "platform": platform.platform(), "backend": jax.default_backend(),
            "devices": [str(d) for d in jax.devices()],
            "thread_environment": {key: os.environ.get(key) for key in
                                   ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "XLA_FLAGS")},
            "process_maxrss_native_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "note": "Single executions are diagnostics, not benchmarks. Compiler temporary bytes and process high-water RSS are not per-call peak live memory.",
            "workloads": results}
    Path(args.output).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
