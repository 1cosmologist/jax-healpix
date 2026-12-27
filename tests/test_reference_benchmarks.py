"""Check numerical comparison and serialization of benchmark records."""

import json

import numpy as np
import pytest

pytest.importorskip("healpy")
pytest.importorskip("ducc0")
pytest.importorskip("scipy")

from benchmarks.reference import comparison, transform_error_breakdown


def test_large_map_comparison_and_json():
    """Allow peak-scaled near-zero errors and record a serializable index."""
    expected = np.array([1000.0, 0.0])
    report = comparison(np.array([1000.0, 1e-8]), expected)
    assert report["worst_index"] == [1]
    assert report["relative_l2_difference"] == pytest.approx(1e-11)
    json.dumps(report)
    with pytest.raises(AssertionError):
        comparison(np.array([1000.0, 1e-4]), expected)


def test_pixel_comparison_is_exact():
    """One incorrect pixel index must fail even for a large reference value."""
    with pytest.raises(AssertionError):
        comparison(np.array([1_000_001]), np.array([1_000_000]), exact=True)


def test_comparison_reports_each_component():
    """Keep component errors distinct when one component is exactly zero."""
    expected = np.array([[1.0, 0.0], [2.0, 3.0]])
    actual = expected.copy()
    actual[1, 0] += 1e-11
    report = comparison(actual, expected)
    assert report["components"][0]["max_abs_difference"] == 0
    assert report["components"][1]["max_abs_difference"] == pytest.approx(1e-11)
    json.dumps(report)
    uneven = np.array([[1e6, 0.0], [1.0, 0.0]])
    wrong = uneven.copy()
    wrong[1, 1] = 1e-8
    with pytest.raises(AssertionError):
        comparison(wrong, uneven)


def test_transform_error_breakdowns():
    """Group map errors by ring and packed alm errors by degree and order."""
    expected = np.ones(6)
    actual = expected + np.arange(1, 7) * 1e-5
    geometry = {"ringstart": np.array([0, 2, 5])}
    rings = transform_error_breakdown(actual, expected, "alm2map_scalar", 2, geometry)[0]
    np.testing.assert_allclose(rings["max_abs_by_ring"], np.array([2, 5, 6]) * 1e-5)
    modes = transform_error_breakdown(actual, expected, "map2alm_scalar_iter0", 2, geometry)[0]
    np.testing.assert_allclose(modes["max_abs_by_degree"], np.array([1, 4, 6]) * 1e-5)
    np.testing.assert_allclose(modes["max_abs_by_order"], np.array([3, 5, 6]) * 1e-5)
