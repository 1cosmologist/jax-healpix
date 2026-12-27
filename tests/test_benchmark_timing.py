"""Check the JAX timing helper's synchronization and reference validation."""

import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.jax_timing import measure_jax


def test_measure_jax_checks_output_and_retains_samples():
    """A compiled callable returns validated output and separate timing series."""
    values = np.arange(4, dtype=np.float32)
    result = measure_jax(lambda x: jnp.sin(x), (values,), np.sin(values), samples=2, warmups=1, rtol=1e-6)
    assert result["compile_requests"] == 1
    assert len(result["warm_execution"]["samples_seconds"]) == 2
    assert len(result["host_to_host"]["samples_seconds"]) == 2
    with pytest.raises(AssertionError):
        measure_jax(lambda x: x + 1, (values,), values, samples=1, warmups=0)
