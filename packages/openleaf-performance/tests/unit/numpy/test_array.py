"""Tests for the array helpers in openleaf.performance.numpy."""

from __future__ import annotations

import numpy as np
import pytest

import openleaf.performance.numpy as anp


class TestLength:
    """Tests for length() with scalars and 0-d arrays."""

    def test_length_scalar(self):
        """Scalar returns 1."""
        assert anp.length(42) == 1

    def test_length_0d_array(self):
        """0-dim numpy array returns 1."""
        assert anp.length(np.float64(3.14)) == 1


class TestAssertEqualShape:
    """Tests for assert_equal_shape()."""

    def test_same_shape_list(self):
        a = np.array([1, 2, 3])
        b = np.array([4, 5, 6])
        anp.assert_equal_shape([a, b])

    def test_different_shape_list_raises(self):
        a = np.array([1, 2, 3])
        b = np.array([4, 5])
        with pytest.raises(ValueError, match="do not have the same shape"):
            anp.assert_equal_shape([a, b])

    def test_same_shape_dict(self):
        a = np.array([1, 2])
        b = np.array([3, 4])
        anp.assert_equal_shape({"a": a, "b": b})

    def test_different_shape_dict_raises(self):
        a = np.array([1, 2])
        b = np.array([3, 4, 5])
        with pytest.raises(ValueError, match="a, b"):
            anp.assert_equal_shape({"a": a, "b": b})

    def test_scalars_same_shape(self):
        anp.assert_equal_shape([1.0, 2.0])


class TestReshapeNonCOrder:
    """Tests for reshape/ravel with non-C order (NumPy fallback)."""

    def test_reshape_fortran_order_numpy(self):
        x = np.array([[1, 2], [3, 4]])
        result = anp.reshape(x, (4,), order="F")
        np.testing.assert_array_equal(result, [1, 3, 2, 4])

    def test_ravel_fortran_order_numpy(self):
        x = np.array([[1, 2], [3, 4]])
        result = anp.ravel(x, order="F")
        np.testing.assert_array_equal(result, [1, 3, 2, 4])


class TestClipMixedBackends:
    """clip must promote mixed numpy/torch arguments like where() does."""

    def test_numpy_x_with_torch_bounds(self):
        torch = pytest.importorskip("torch")
        x = np.array([0.5, 2.5, -1.0])
        result = anp.clip(x, torch.tensor(0.0), torch.tensor(2.0))
        assert result.tolist() == pytest.approx([0.5, 2.0, 0.0])
