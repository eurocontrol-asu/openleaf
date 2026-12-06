from __future__ import annotations

import numpy as np
import pytest

from openleaf.performance.numpy.interpolate import interpn


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def linear_grid():
    """Simple 2D linear interpolation grid."""
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 1.0, 2.0])
    # values = x + 2*y on the grid
    values = np.array(
        [
            [0.0, 2.0, 4.0],
            [1.0, 3.0, 5.0],
            [2.0, 4.0, 6.0],
        ]
    )
    return (x, y), values


# ---------------------------------------------------------------------------
# Functional tests
# ---------------------------------------------------------------------------


def test_interpn_linear_reproduces_linear_function(linear_grid):
    """Linear interpolation is exact for a function linear in each axis."""
    points, values = linear_grid
    xi = np.array([[0.5, 0.5], [1.0, 1.0], [1.5, 0.5]])

    result = interpn(points, values, xi, method="linear", bounds_error=False, fill_value=None)

    expected = np.array([1.5, 3.0, 2.5])  # x + 2*y
    np.testing.assert_allclose(result, expected, atol=1e-10)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_interpn_linear_no_fill_value_extrapolates(linear_grid):
    """fill_value=None extrapolates outside the grid, as scipy does."""
    points, values = linear_grid
    xi = np.array([[3.0, 1.0], [-1.0, 1.0]])

    result = interpn(points, values, xi, method="linear", bounds_error=False, fill_value=None)

    expected = np.array([5.0, 1.0])  # x + 2*y
    np.testing.assert_allclose(result, expected, atol=1e-10)


def test_interpn_single_point_result_shape():
    """A single query point returns a one-element array."""
    x = np.array([0.0, 1.0, 2.0])
    values = np.array([0.0, 1.0, 4.0])
    xi = np.array([1.0])

    result = interpn((x,), values, xi, method="linear", bounds_error=False, fill_value=None)

    assert np.asarray(result).shape == (1,)
    assert float(result[0]) == pytest.approx(1.0)
