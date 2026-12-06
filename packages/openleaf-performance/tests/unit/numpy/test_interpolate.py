from __future__ import annotations

import numpy as np
import pytest

from openleaf.performance.numpy.interpolate import interpn


# ---------------------------------------------------------------------------
# Regression tests — interpn input mutation, bounds ordering
# ---------------------------------------------------------------------------


class TestInterpnDoesNotMutateInputs:
    """interpn must never write into the caller's xi array."""

    @pytest.mark.parametrize("method", ["linear", "nearest"])
    def test_out_of_bounds_query_leaves_caller_xi_untouched(self, method):
        points = (np.linspace(0.0, 5.0, 6), np.linspace(0.0, 4.0, 5))
        values = np.arange(30.0).reshape(6, 5)
        xi = np.array([[2.0, 2.0], [9.0, -3.0]])  # second point out of bounds
        xi_before = xi.copy()

        interpn(points, values, xi, method=method, bounds_error=False, fill_value=None)
        np.testing.assert_array_equal(xi, xi_before)


class TestInterpnBoundsErrorOrdering:
    """bounds_error=True must raise for OOB points even when fill_value=None."""

    @pytest.mark.parametrize("method", ["linear", "nearest"])
    def test_bounds_error_raises_with_fill_value_none(self, method):
        points = (np.linspace(0.0, 5.0, 6), np.linspace(0.0, 4.0, 5))
        values = np.arange(30.0).reshape(6, 5)
        xi = np.array([[9.0, 2.0]])  # out of bounds

        with pytest.raises(ValueError, match="out of bounds"):
            interpn(points, values, xi, method=method, bounds_error=True, fill_value=None)
