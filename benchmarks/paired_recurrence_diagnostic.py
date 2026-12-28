"""Record the L5 near-pole accuracy comparison against DUCC."""

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import ducc0
import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_paired_recurrence import basis_matrix, ducc_single_mode
from jax_healpix._latitude import alm_to_modes


def main():
    """Record both formulations' errors for the fixed near-pole fixture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    lmax, mmax = 3071, 0
    theta = np.array([0.0, 1e-8, 1e-7, 1e-6, 0.01, np.pi / 2])
    alm = np.zeros(lmax + 1, dtype=np.complex128)
    alm[-1] = 1
    reference = ducc_single_mode(theta, lmax, mmax).real
    paired = basis_matrix(theta, lmax, mmax)[:, -1]
    general = np.asarray(jax.jit(lambda a: alm_to_modes(a, theta, lmax, mmax))(alm))[:, 0].real
    results = {}
    for name, actual in (("paired_two_degree", paired), ("general_one_degree", general)):
        delta = np.abs(actual - reference)
        results[name] = {"values": actual.tolist(), "absolute_errors": delta.tolist(),
                         "relative_l2": float(np.linalg.norm(delta) / np.linalg.norm(reference)),
                         "peak_scaled_max": float(np.max(delta) / np.max(np.abs(reference))),
                         "worst_index": int(np.argmax(delta))}
    data = {"lmax": lmax, "mmax": mmax, "theta": theta.tolist(),
            "reference": reference.tolist(), "results": results,
            "jax": jax.__version__, "ducc": ducc0.__version__, "numpy": np.__version__,
            "platform": platform.platform(), "backend": jax.default_backend(),
            "devices": [str(d) for d in jax.devices()],
            "thread_environment": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
            "note": "One single-mode accuracy diagnostic, not a timing benchmark."}
    Path(args.output).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
