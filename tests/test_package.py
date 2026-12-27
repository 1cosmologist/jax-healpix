"""Verify the package's reference-independent import contract."""

import os
import subprocess
import sys
from pathlib import Path


def test_import_does_not_require_reference_packages():
    """Import without healpy or DUCC and preserve the caller's JAX x64 setting."""
    source = Path(__file__).resolve().parents[1] / "src"
    script = """
import builtins
import jax

before = jax.config.jax_enable_x64
original_import = builtins.__import__

def guarded_import(name, *args, **kwargs):
    if name.split('.')[0] in {'healpy', 'ducc0'}:
        raise AssertionError(f'unexpected reference import: {name}')
    return original_import(name, *args, **kwargs)

builtins.__import__ = guarded_import
import jax_healpix
assert jax.config.jax_enable_x64 == before
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(source)
    subprocess.run([sys.executable, "-c", script], env=env, check=True)
