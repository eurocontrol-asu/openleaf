"""Tests for interpn in openleaf.performance.numpy.interpolate.

Covers unit tests, functional paths, and edge cases for the interpn
function.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import interpolate as scipy_interpolate

from openleaf.performance.numpy.interpolate import interpn


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def grid_2d():
    """2D regular grid with known values for interpolation tests."""
    x = np.linspace(0.0, 2.0, 10)
    y = np.linspace(0.0, 3.0, 10)
    # f(x, y) = x + y
    xx, yy = np.meshgrid(x, y, indexing="ij")
    values = xx + yy
    return (x, y), values


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


class TestInterpnNumpyLinear:
    """Test interpn with NumPy arrays and linear method."""

    def test_interpn_numpy_linear(self, grid_2d):
        """Result matches scipy.interpolate.interpn for linear method."""
        points, values = grid_2d
        xi = np.array([[0.5, 1.5], [1.0, 2.0]])

        result = interpn(points, values, xi, method="linear")
        expected = scipy_interpolate.interpn(points, values, xi, method="linear")

        np.testing.assert_allclose(result, expected)


class TestInterpnNumpyNearest:
    """Test interpn with NumPy arrays and nearest method."""

    def test_interpn_numpy_nearest(self, grid_2d):
        """Result matches scipy.interpolate.interpn for nearest method."""
        points, values = grid_2d
        xi = np.array([[0.3, 1.7], [1.6, 0.4]])

        result = interpn(points, values, xi, method="nearest")
        expected = scipy_interpolate.interpn(points, values, xi, method="nearest")

        np.testing.assert_allclose(result, expected)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestInterpnEdgeCases:
    """Edge cases for interpn."""

    @pytest.mark.parametrize("method", ["bspline", "cubic"])
    def test_unsupported_method_raises(self, grid_2d, method):
        """Methods other than linear and nearest raise ValueError."""
        points, values = grid_2d
        xi = np.array([[0.5, 1.5]])

        with pytest.raises(ValueError, match="not a valid option"):
            interpn(points, values, xi, method=method)

    def test_wrong_values_shape(self, grid_2d):
        """values.shape != implied_values_shape raises ValueError."""
        points, _ = grid_2d
        wrong_values = np.zeros((2, 4))  # Should be (3, 4)
        xi = np.array([[0.5, 1.5]])

        with pytest.raises(ValueError, match="shape"):
            interpn(points, wrong_values, xi)

    def test_out_of_bounds_with_bounds_error(self, grid_2d):
        """xi outside grid with bounds_error=True raises ValueError."""
        points, values = grid_2d
        xi = np.array([[5.0, 1.0]])  # x=5.0 is outside [0, 2]

        with pytest.raises(ValueError, match="out of bounds"):
            interpn(points, values, xi, method="linear", bounds_error=True)

    def test_out_of_bounds_fill_value_zero(self, grid_2d):
        """xi outside grid with fill_value=0 returns 0 for OOB points."""
        points, values = grid_2d
        xi = np.array([[5.0, 1.5]])  # x=5.0 is outside [0, 2]

        result = interpn(points, values, xi, method="linear", bounds_error=False, fill_value=0)

        np.testing.assert_allclose(result, 0.0, atol=1e-12)

    def test_scalar_xi(self):
        """Scalar xi is promoted to a one-point query."""
        points = (np.linspace(0.0, 2.0, 10),)
        values = np.linspace(10.0, 30.0, 10)

        result = interpn(points, values, 1.5, method="linear")

        np.testing.assert_allclose(result, [25.0])

    def test_1d_xi(self):
        """1D xi array is reshaped to one query point per element."""
        points = (np.linspace(0.0, 2.0, 10),)
        values = np.linspace(10.0, 30.0, 10)
        xi = np.array([0.5, 1.5])

        result = interpn(points, values, xi, method="linear")

        np.testing.assert_allclose(result, [15.0, 25.0])
