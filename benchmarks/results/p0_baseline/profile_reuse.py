"""Profile warm stage calls and verify a JIT is reused with changed inputs."""

import json
import sys
from pathlib import Path

import ducc0
import jax
import numpy as np

from jax_healpix._latitude import alm_to_modes, modes_to_alm
from jax_healpix._longitude import map_to_modes, modes_to_map
from jax_healpix.sphtfunc import Alm


def main():
    """Check both inputs against DUCC and record tracing and a CPU trace."""
    output = Path(sys.argv[1])
    rng = np.random.default_rng(1729)
    nlat, nlon = 128, 16
    lmax = mmax = 3 * nlat - 1
    latinfo = ducc0.healpix.Healpix_Base(nlat, "RING").sht_info()
    theta = latinfo["theta"]
    alm = rng.standard_normal(Alm.getsize(lmax, mmax)) + 1j * rng.standard_normal(Alm.getsize(lmax, mmax))
    leg = rng.standard_normal((len(theta), mmax + 1)) + 1j * rng.standard_normal((len(theta), mmax + 1))
    loninfo = ducc0.healpix.Healpix_Base(nlon, "RING").sht_info()
    loninfo = {k: loninfo[k] for k in ("nphi", "phi0", "ringstart")}
    mlon = 3 * nlon - 1
    sky = rng.standard_normal(12 * nlon**2)
    modes = rng.standard_normal((4 * nlon - 1, mlon + 1)) + 1j * rng.standard_normal((4 * nlon - 1, mlon + 1))
    cases = (
        ("latitude_synthesis", alm, lambda x: alm_to_modes(x, theta, lmax, mmax),
         lambda x: ducc0.sht.alm2leg(alm=x[None], theta=theta, lmax=lmax, nthreads=1)[0]),
        ("latitude_transpose", leg, lambda x: modes_to_alm(x, theta, lmax, mmax),
         lambda x: ducc0.sht.leg2alm(leg=x[None], theta=theta, lmax=lmax, nthreads=1)[0]),
        ("longitude_analysis", sky, lambda x: map_to_modes(x, nlon, mlon),
         lambda x: ducc0.sht.map2leg(map=x[None], mmax=mlon, nthreads=1, **loninfo)[0]),
        ("longitude_synthesis", modes, lambda x: modes_to_map(x, nlon),
         lambda x: ducc0.sht.leg2map(leg=x[None], nthreads=1, **loninfo)[0]),
    )
    results, compiled_calls = {}, []
    for name, original, function, reference in cases:
        traces = [0]

        def counted(value):
            """Count Python traces while preserving the stage's behavior."""
            traces[0] += 1
            return function(value)

        jitted = jax.jit(counted)
        errors = []
        for value in (original, original * 0.7 + 0.2):
            expected = reference(value)
            actual = np.asarray(jitted(value).block_until_ready())
            delta = np.abs(actual - expected)
            errors.append(float(np.linalg.norm(delta.ravel()) / np.linalg.norm(expected.ravel())))
            np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-11)
        assert traces[0] == 1, (name, traces[0])
        results[name] = {"python_traces": traces[0], "relative_l2": errors}
        compiled_calls.append((name, jitted, jax.device_put(original)))
    jax.profiler.start_trace(output / "trace")
    try:
        for name, function, value in compiled_calls:
            with jax.profiler.TraceAnnotation(name):
                for _ in range(2):
                    function(value).block_until_ready()
    finally:
        jax.profiler.stop_trace()
    (output / "reuse.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
