"""Profile verified, warm HEALPix latitude calls and save optimized HLO."""

import argparse
import json
import os
import platform
from pathlib import Path

import ducc0
import jax
import numpy as np

from jax_healpix._latitude import healpix_alm_to_modes, healpix_modes_to_alm
from jax_healpix.pixelfunc import ring_geometry
from jax_healpix.sphtfunc import Alm
from jax_timing import _timed


def main():
    """Check both directions against DUCC, then trace synchronized warm calls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nside", type=int, default=128)
    parser.add_argument("--order-block-size", type=int, default=128)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.nside < 1 or args.order_block_size < 1:
        parser.error("nside and block size must be positive")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    nside, lmax = args.nside, 3 * args.nside - 1
    theta = np.asarray(ring_geometry(nside).theta)
    rng = np.random.default_rng(1729)
    alm = rng.standard_normal(Alm.getsize(lmax, lmax)) + 1j * rng.standard_normal(Alm.getsize(lmax, lmax))
    modes = rng.standard_normal((theta.size, lmax + 1)) + 1j * rng.standard_normal((theta.size, lmax + 1))
    kwargs = dict(theta=theta, lmax=lmax, nthreads=1)
    expected_modes = ducc0.sht.alm2leg(alm=alm[None], **kwargs)[0]
    expected_alm = ducc0.sht.leg2alm(leg=modes[None], **kwargs)[0]
    cases = []
    for label, block, fast in (("control", None, False), ("candidate", args.order_block_size, True)):
        synth = lambda a, b=block, f=fast: healpix_alm_to_modes(
            a, nside, lmax, lmax, order_block_size=b, scaling_fast_path=f)
        transpose = lambda x, b=block, f=fast: healpix_modes_to_alm(
            x, nside, lmax, lmax, order_block_size=b, scaling_fast_path=f)
        cases.extend(((label + "_synthesis", synth, alm, expected_modes),
                      (label + "_transpose", transpose, modes, expected_alm)))
    results, compiled_calls = {}, []
    for name, function, value, expected in cases:
        device_value = jax.device_put(value).block_until_ready()
        lowered, lowering = _timed(lambda: jax.jit(function).lower(device_value))
        compiled, compilation = _timed(lowered.compile)
        actual, first = _timed(lambda: compiled(device_value).block_until_ready())
        delta = np.abs(np.asarray(actual) - expected)
        relative_l2 = float(np.linalg.norm(delta.ravel()) / np.linalg.norm(expected.ravel()))
        peak_scaled = float(np.max(delta) / np.max(np.abs(expected)))
        if relative_l2 > 1e-10 or peak_scaled > 1e-9:
            raise ValueError(f"{name} failed the accuracy gates: {relative_l2}, {peak_scaled}")
        for _ in range(3):
            compiled(device_value).block_until_ready()
        memory = compiled.memory_analysis()
        results[name] = {"relative_l2": relative_l2, "peak_scaled_max_abs": peak_scaled,
                         "lowering_seconds": lowering, "compilation_seconds": compilation,
                         "first_execution_seconds": first,
                         "compiled_memory_bytes": None if memory is None else {
                             key: getattr(memory, key) for key in
                             ("argument_size_in_bytes", "output_size_in_bytes", "alias_size_in_bytes",
                              "temp_size_in_bytes", "generated_code_size_in_bytes")}}
        (output / f"{name}.optimized_hlo.txt").write_text(compiled.as_text())
        compiled_calls.append((name, compiled, device_value))
    jax.profiler.start_trace(output / "trace")
    try:
        for name, function, value in compiled_calls:
            with jax.profiler.TraceAnnotation(name):
                for _ in range(2):
                    function(value).block_until_ready()
    finally:
        jax.profiler.stop_trace()
    data = {"nside": nside, "lmax": lmax, "mmax": lmax, "seed": 1729,
            "candidate_block_size": args.order_block_size, "jax": jax.__version__,
            "ducc": ducc0.__version__, "numpy": np.__version__, "platform": platform.platform(),
            "backend": jax.default_backend(), "devices": [str(d) for d in jax.devices()],
            "thread_environment": {key: os.environ.get(key) for key in
                                   ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "XLA_FLAGS")},
            "note": "Trace calls are instrumented; use independent benchmark records for timings. Compiler buffers are not peak live memory.",
            "workloads": results}
    (output / "profile.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
