"""Record verified, host-resident healpy and DUCC reference timings as JSON.

Run with a fixed OMP_NUM_THREADS before Python starts; see benchmarks/README.md.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import resource
import statistics
import subprocess
import time
from pathlib import Path

import ducc0
import healpy as hp
import jax
import jaxlib
import numpy as np
import scipy


def high_water_bytes():
    """Return process peak RSS in bytes, accounting for OS-specific units."""
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system() == "Darwin" else value * 1024)


def processor():
    """Return the CPU model when the operating system exposes it."""
    if platform.system() == "Darwin":
        result = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        if result.returncode == 0:
            return result.stdout.strip()
        result = subprocess.run(["system_profiler", "SPHardwareDataType"], capture_output=True, text=True)
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                if line.strip().startswith("Chip:"):
                    return line.split(":", 1)[1].strip()
    return platform.processor() or "unavailable"


def graphics_adapters():
    """Return reported macOS GPU model names without collecting device IDs."""
    if platform.system() != "Darwin":
        return []
    result = subprocess.run(["system_profiler", "SPDisplaysDataType"], capture_output=True, text=True)
    if result.returncode != 0:
        return []
    return [line.split(":", 1)[1].strip() for line in result.stdout.splitlines() if line.strip().startswith("Chipset Model:")]


def elapsed_call(func):
    """Time a synchronous host function and return its output and seconds."""
    start = time.perf_counter_ns()
    value = func()
    return value, (time.perf_counter_ns() - start) * 1e-9


def measure(func, first_seconds, warmups, samples, units):
    """Collect repeated host timings after a separately measured first call."""
    for _ in range(warmups):
        func()
    times = [elapsed_call(func)[1] for _ in range(samples)]
    median = statistics.median(times)
    return {
        "first_seconds": first_seconds,
        "warmups": warmups,
        "samples_seconds": times,
        "median_seconds": median,
        "p95_seconds": float(np.percentile(times, 95)),
        "throughput_items_per_second": units / median,
        "process_peak_rss_bytes_after": high_water_bytes(),
        "plan_seconds": None,
        "compilation_seconds": None,
        "compilation_count": 0,
        "transfer_seconds": 0.0,
    }


def comparison(actual, expected, exact=False):
    """Check reference agreement and return errors under the large-map budget."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or not np.all(np.isfinite(actual)) or not np.all(np.isfinite(expected)):
        raise AssertionError("reference outputs have different shapes or non-finite values")
    if exact:
        np.testing.assert_array_equal(actual, expected)
    difference = np.abs(actual - expected)
    flat_index = int(np.argmax(difference))
    max_error = float(difference.flat[flat_index])
    peak = float(np.max(np.abs(expected)))
    norm = float(np.linalg.norm(expected.ravel()))
    relative_l2 = float(np.linalg.norm(difference.ravel()) / norm) if norm else None
    if not exact and (max_error > (1e-9 * peak if peak else 1e-12) or (relative_l2 is not None and relative_l2 > 1e-10)):
        raise AssertionError(f"reference discrepancy: max_abs={max_error}, peak={peak}, relative_l2={relative_l2}, index={np.unravel_index(flat_index, difference.shape)}")
    report = {
        "verified_max_abs_difference": max_error,
        "reference_peak_abs": peak,
        "relative_l2_difference": relative_l2,
        "worst_index": [int(index) for index in np.unravel_index(flat_index, difference.shape)],
    }
    if actual.ndim > 1:
        report["components"] = []
        for component, reference in zip(difference, expected):
            component_norm = float(np.linalg.norm(reference.ravel()))
            component_peak = float(np.max(np.abs(reference)))
            component_max = float(np.max(component))
            component_relative = float(np.linalg.norm(component.ravel()) / component_norm) if component_norm else None
            if not exact and (component_max > (1e-9 * component_peak if component_peak else 1e-12) or (component_relative is not None and component_relative > 1e-10)):
                raise AssertionError(f"reference component discrepancy: max_abs={component_max}, peak={component_peak}, relative_l2={component_relative}")
            report["components"].append({
                "max_abs_difference": component_max,
                "reference_peak_abs": component_peak,
                "relative_l2_difference": component_relative,
            })
    return report


def transform_error_breakdown(actual, expected, case, lmax, geometry):
    """Report maximum errors by ring or by packed harmonic degree and order."""
    difference = np.abs(np.asarray(actual) - np.asarray(expected))
    if difference.ndim == 1:
        difference = difference[None, :]
    breakdown = []
    for component in difference:
        if case.startswith("alm2map"):
            starts = geometry["ringstart"].astype(np.intp)
            breakdown.append({"max_abs_by_ring": np.maximum.reduceat(component, starts).tolist()})
        elif case.startswith("map2alm"):
            by_degree = np.zeros(lmax + 1)
            by_order = np.zeros(lmax + 1)
            for order in range(lmax + 1):
                start = order * (2 * lmax + 1 - order) // 2 + order
                segment = component[start:start + lmax - order + 1]
                by_order[order] = np.max(segment)
                np.maximum(by_degree[order:], segment, out=by_degree[order:])
            breakdown.append({"max_abs_by_degree": by_degree.tolist(), "max_abs_by_order": by_order.tolist()})
    return breakdown


def main():
    """Validate and time scalar, polarized, pixel, and spectrum reference calls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nside", type=int, default=32)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--pixel-samples", type=int, default=100_000)
    parser.add_argument("--max-memory-gib", type=float, default=4.0)
    parser.add_argument("--accuracy-only", action="store_true", help="Run each comparison once without timing samples.")
    parser.add_argument(
        "--case", action="append",
        choices=["alm2map_scalar", "map2alm_scalar_iter0", "map2alm_scalar_iter3",
                 "alm2map_polarized", "map2alm_polarized_iter0", "map2alm_polarized_iter3",
                 "ang2pix", "alm2cl"],
        help="Run only this case; repeat to select more than one.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.nside < 1 or args.threads < 1 or args.samples < 1 or args.warmups < 0 or args.pixel_samples < 1:
        parser.error("nside, threads, samples and pixel-samples must be positive; warmups must be nonnegative")
    if os.environ.get("OMP_NUM_THREADS") != str(args.threads):
        parser.error("set OMP_NUM_THREADS to --threads before starting Python")

    nside, lmax = args.nside, 3 * args.nside - 1
    npix = 12 * nside * nside
    # Heuristic preflight only: actual peak native allocations vary by backend.
    estimate = 512 * 1024**2 + 8192 * nside * nside + 96 * args.pixel_samples
    if estimate > args.max_memory_gib * 1024**3:
        parser.error(f"estimated working set {estimate / 1024**3:.2f} GiB exceeds --max-memory-gib")
    setup_start = time.perf_counter_ns()
    rng = np.random.default_rng(1729)
    size = hp.Alm.getsize(lmax)
    alms = rng.standard_normal((3, size)) + 1j * rng.standard_normal((3, size))
    alms[:, :lmax + 1] = alms[:, :lmax + 1].real
    alms[1:, :2] = 0
    alms[1:, lmax + 1] = 0
    maps = rng.standard_normal((3, npix))
    angles = np.column_stack((np.arccos(rng.uniform(-1, 1, args.pixel_samples)), rng.uniform(0, 2 * np.pi, args.pixel_samples)))
    geometry_start = time.perf_counter_ns()
    base = ducc0.healpix.Healpix_Base(nside, "RING")
    geo = base.sht_info()
    geometry_seconds = (time.perf_counter_ns() - geometry_start) * 1e-9
    setup_seconds = (time.perf_counter_ns() - setup_start) * 1e-9
    common = {"lmax": lmax, "mmax": lmax, "nthreads": args.threads, **geo}
    area = 4 * np.pi / npix
    metadata = {
        "recorded_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "nside": nside, "lmax": lmax, "mmax": lmax, "npix": npix, "batch_size": 1,
        "ring_colatitude_rad": geo["theta"].tolist(),
        "requested_samples": 0 if args.accuracy_only else args.samples,
        "pixel_samples": args.pixel_samples, "max_memory_gib": args.max_memory_gib,
        "selected_cases": args.case or "all",
        "mode": "accuracy_only" if args.accuracy_only else "timing",
        "precision": "float64/complex128", "seed": 1729, "threads": args.threads,
        "thread_environment": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "platform": platform.platform(), "cpu": processor(), "logical_cpus": os.cpu_count(), "graphics_adapters": graphics_adapters(),
        "jax_backend": jax.default_backend(), "jax_devices": [str(device) for device in jax.devices()],
        "gpu_driver": "not queried",
        "versions": {"python": platform.python_version(), "healpy": hp.__version__, "ducc0": ducc0.__version__, "numpy": np.__version__, "scipy": scipy.__version__, "jax": jax.__version__, "jaxlib": jaxlib.__version__},
        "estimated_working_set_bytes": estimate, "setup_seconds": setup_seconds, "ducc_geometry_seconds": geometry_seconds,
        "peak_rss_note": "Process-wide high-water RSS, not isolated per-call live allocation.",
        "comparison_note": "Reference-only CPU timings; no JAX candidate, compilation, or transfers measured.",
    }
    results = []
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def checkpoint(complete=False):
        """Preserve completed records if a later workload cannot be measured."""
        args.output.write_text(json.dumps({"complete": complete, "metadata": metadata, "results": results}, indent=2) + "\n")

    checkpoint()

    def ducc_pol_synthesis():
        """Synthesize scalar T and spin-2 Q/U in HEALPix component order."""
        return np.concatenate((ducc0.sht.synthesis(alm=alms[:1], spin=0, **common), ducc0.sht.synthesis(alm=alms[1:], spin=2, **common)))

    def ducc_pol_analysis():
        """Apply the uniformly weighted scalar and spin-2 adjoints."""
        return np.concatenate((ducc0.sht.adjoint_synthesis(map=maps[:1], spin=0, **common), ducc0.sht.adjoint_synthesis(map=maps[1:], spin=2, **common))) * area

    def ducc_iterated(sky, polarized):
        """Apply uniform analysis followed by three residual refinements."""
        def synthesis(coefficients):
            """Synthesize the scalar or polarized coefficient array."""
            if polarized:
                return np.concatenate((ducc0.sht.synthesis(alm=coefficients[:1], spin=0, **common), ducc0.sht.synthesis(alm=coefficients[1:], spin=2, **common)))
            return ducc0.sht.synthesis(alm=coefficients, spin=0, **common)

        def analysis(current):
            """Apply the corresponding uniform-weight analysis."""
            if polarized:
                return area * np.concatenate((ducc0.sht.adjoint_synthesis(map=current[:1], spin=0, **common), ducc0.sht.adjoint_synthesis(map=current[1:], spin=2, **common)))
            return area * ducc0.sht.adjoint_synthesis(map=current, spin=0, **common)

        coefficients = analysis(sky)
        for _ in range(3):
            coefficients += analysis(sky - synthesis(coefficients))
        return coefficients

    cases = [
        ("alm2map_scalar", lambda: hp.alm2map(alms[0], nside, lmax=lmax, pol=False), lambda: ducc0.sht.synthesis(alm=alms[:1], spin=0, **common)[0], npix),
        ("map2alm_scalar_iter0", lambda: hp.map2alm(maps[0], lmax=lmax, iter=0, pol=False), lambda: ducc0.sht.adjoint_synthesis(map=maps[:1], spin=0, **common)[0] * area, size),
        ("map2alm_scalar_iter3", lambda: hp.map2alm(maps[0], lmax=lmax, iter=3, pol=False), lambda: ducc_iterated(maps[:1], False)[0], size),
        ("alm2map_polarized", lambda: hp.alm2map(alms, nside, lmax=lmax, pol=True), ducc_pol_synthesis, 3 * npix),
        ("map2alm_polarized_iter0", lambda: hp.map2alm(maps, lmax=lmax, iter=0, pol=True), ducc_pol_analysis, 3 * size),
        ("map2alm_polarized_iter3", lambda: hp.map2alm(maps, lmax=lmax, iter=3, pol=True), lambda: ducc_iterated(maps, True), 3 * size),
        ("ang2pix", lambda: hp.ang2pix(nside, angles[:, 0], angles[:, 1]), lambda: base.ang2pix(angles, nthreads=args.threads), args.pixel_samples),
    ]
    for name, healpy_call, ducc_call, units in cases:
        if args.case and name not in args.case:
            continue
        hp_result, hp_first = elapsed_call(healpy_call)
        ducc_result, ducc_first = elapsed_call(ducc_call)
        errors = comparison(hp_result, ducc_result, exact=name == "ang2pix")
        if name != "ang2pix":
            errors["transform_error_breakdown"] = transform_error_breakdown(hp_result, ducc_result, name, lmax, geo)
        del hp_result, ducc_result
        for library, func, first in (("healpy", healpy_call, hp_first), ("ducc0", ducc_call, ducc_first)):
            result = {"case": name, "library": library, "items": units, **errors}
            if args.accuracy_only:
                result["first_seconds"] = first
            else:
                result.update(measure(func, first, args.warmups, args.samples, units))
            results.append(result)
            checkpoint()

    if not args.case or "alm2cl" in args.case:
        # Independently sum packed coefficients by degree, with positive m doubled.
        ell, order = hp.Alm.getlm(lmax)
        expected_cl = np.bincount(ell, weights=(np.abs(alms[0]) ** 2) * np.where(order == 0, 1, 2), minlength=lmax + 1) / (2 * np.arange(lmax + 1) + 1)
        spectrum = lambda: hp.alm2cl(alms[0], lmax=lmax)
        spectrum_result, first = elapsed_call(spectrum)
        np.testing.assert_allclose(spectrum_result, expected_cl, rtol=1e-11, atol=1e-12)
        result = {"case": "alm2cl", "library": "healpy", "items": size, **comparison(spectrum_result, expected_cl)}
        if args.accuracy_only:
            result["first_seconds"] = first
        else:
            result.update(measure(spectrum, first, args.warmups, args.samples, size))
        results.append(result)
    checkpoint(complete=True)
    print(f"Wrote {len(results)} validated benchmark records to {args.output}")


if __name__ == "__main__":
    main()
