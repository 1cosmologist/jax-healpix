"""Check static reference-audit evidence against known healpy contracts."""

import pytest

pytest.importorskip("healpy")

from tools.audit_reference import inspect_name


def test_python_source_evidence():
    """Find known assertions, exceptions, and data arguments in the reference."""
    alm = inspect_name("healpy.Alm.getlm", None)
    assert alm["source_kind"] == "python"
    assert alm["assertions_present"]
    transform = inspect_name("healpy.map2alm", None)
    assert "RuntimeError" in transform["syntactic_raises"]
    assert "use_pixel_weights" in transform["data_arguments"]
    assert next(param for param in transform["parameters"] if param["name"] == "maps")["required"]
    assert "data.get_pkg_data_filename" in transform["possible_io_calls"]
    assert transform["reference_identity"] == inspect_name("healpy.sphtfunc.map2alm", None)["reference_identity"]
    assert inspect_name("healpy.Rotator.mat", None)["source_kind"] == "python"
