"""Measure a fixed-shape JAX callable with synchronized, verified outputs."""

import statistics
import time

import jax
import numpy as np


def _timed(function):
    """Return a function's result and elapsed wall time in seconds."""
    start = time.perf_counter_ns()
    result = function()
    return result, (time.perf_counter_ns() - start) * 1e-9


def _summary(samples):
    """Summarize timing samples while retaining the raw measurements."""
    return {"samples_seconds": samples, "median_seconds": statistics.median(samples), "p95_seconds": float(np.percentile(samples, 95))}


def measure_jax(function, host_args, expected, *, samples=20, warmups=3, rtol=1e-11, atol=1e-12,
                diagnostics=None):
    """Compile and time a callable, including separate transfers and end-to-end runs.

    ``host_args`` is a tuple of positional arguments; each argument and the
    expected output may be a pytree of arrays. The result is checked before
    timing; integer leaves must agree exactly. All device calls are synchronized.
    The callable must be traceable with the provided shapes. Device memory is
    reported only when the JAX backend exposes it. An optional diagnostics
    callable receives the verified host result and reference.
    """
    if samples < 1 or warmups < 0:
        raise ValueError("samples must be positive and warmups nonnegative")

    def transfer():
        """Copy arguments to a device and wait for completion."""
        return jax.block_until_ready(jax.tree.map(jax.device_put, host_args))

    device_args, transfer_seconds = _timed(transfer)
    jitted = jax.jit(function)
    lowered, lowering_seconds = _timed(lambda: jitted.lower(*device_args))
    compiled, compilation_seconds = _timed(lowered.compile)
    actual, first_seconds = _timed(lambda: jax.block_until_ready(compiled(*device_args)))
    actual_host, return_transfer_seconds = _timed(lambda: jax.device_get(actual))
    if jax.tree.structure(actual_host) != jax.tree.structure(expected):
        raise AssertionError("candidate and reference output structures differ")
    for observed, reference in zip(jax.tree.leaves(actual_host), jax.tree.leaves(expected)):
        observed, reference = np.asarray(observed), np.asarray(reference)
        if observed.shape != reference.shape or observed.dtype != reference.dtype:
            raise AssertionError("candidate and reference output shape or dtype differs")
        if np.issubdtype(reference.dtype, np.inexact):
            np.testing.assert_allclose(observed, reference, rtol=rtol, atol=atol, equal_nan=False)
        else:
            np.testing.assert_array_equal(observed, reference)

    def execute():
        """Run with resident arguments and synchronize the result."""
        return jax.block_until_ready(compiled(*device_args))

    def end_to_end():
        """Include input and output transfers in a host-to-host call."""
        return jax.device_get(compiled(*transfer()))

    for _ in range(warmups):
        execute()
        end_to_end()
    warm_times = [_timed(execute)[1] for _ in range(samples)]
    end_to_end_times = [_timed(end_to_end)[1] for _ in range(samples)]
    devices = jax.devices()
    memory = [device.memory_stats() for device in devices]
    memory_analysis = compiled.memory_analysis()
    result = {
        "host_to_device_seconds": transfer_seconds,
        "device_to_host_seconds": return_transfer_seconds,
        "lowering_seconds": lowering_seconds,
        "compilation_seconds": compilation_seconds,
        "compile_requests": 1,
        "compilation_count": None,
        "first_execution_seconds": first_seconds,
        "warm_execution": _summary(warm_times),
        "host_to_host": _summary(end_to_end_times),
        "device_memory_stats": memory,
        "compiled_memory_bytes": None if memory_analysis is None else {
            key: getattr(memory_analysis, key) for key in
            ("argument_size_in_bytes", "output_size_in_bytes", "alias_size_in_bytes",
             "temp_size_in_bytes", "generated_code_size_in_bytes")},
        "devices": [str(device) for device in devices],
    }
    if diagnostics is not None:
        result["accuracy"] = diagnostics(actual_host, expected)
    return result
