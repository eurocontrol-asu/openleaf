# SPDX-License-Identifier: EUPL-1.2 AND MIT
# Copyright (c) 2026 EUROCONTROL
#
# Portions derived from AeroSandbox (https://github.com/peterdsharpe/AeroSandbox)
# Copyright (c) 2019-2023 Peter Sharpe - MIT License (see LICENSES/MIT-aerosandbox.txt)

"""
Interpolation functions for 1D and N-D data.

Provides NumPy/SciPy-like interpolation functions on NumPy arrays.
"""

from __future__ import annotations


__all__ = [
    "interp",
    "interpn",
    "is_data_structured",
]

from typing import Literal

import numpy as _onp
from scipy import interpolate as _interpolate

from openleaf.performance.numpy.array import array


def interp(x, xp, fp, left=None, right=None, period=None):
    """
    One-dimensional linear interpolation, analogous to numpy.interp().

    Returns the one-dimensional piecewise linear interpolant to a function with given discrete data points (xp, fp),
    evaluated at x.

    See syntax here: https://numpy.org/doc/stable/reference/generated/numpy.interp.html

    Specific notes: xp is assumed to be sorted.
    """
    return _onp.interp(x=x, xp=xp, fp=fp, left=left, right=right, period=period)


def is_data_structured(
    x_data_coordinates: tuple[_onp.ndarray], y_data_structured: _onp.ndarray
) -> bool:
    """
    Determines if the shapes of a given dataset are consistent with "structured" (i.e. gridded) data.

    For this to evaluate True, the inputs should be:

        x_data_coordinates: A tuple or list of 1D ndarrays that represent coordinates along each axis of a N-dimensional hypercube.

        y_data_structured: The values of some scalar defined on that N-dimensional hypercube, expressed as an
        N-dimesional array. In other words, y_data_structured is evaluated at `np.meshgrid(*x_data_coordinates,
        indexing="ij")`.

    Returns: Boolean of whether the above description is true.
    """
    try:
        for coordinates in x_data_coordinates:
            if len(coordinates.shape) != 1:
                return False

        implied_y_data_shape = tuple(len(coordinates) for coordinates in x_data_coordinates)
        if y_data_structured.shape != implied_y_data_shape:
            return False
    except TypeError:  # if x_data_coordinates is not iterable, for instance
        return False
    except AttributeError:  # if y_data_structured has no shape, for instance
        return False

    return True


def _validate_interpn_inputs(
    points: tuple[_onp.ndarray],
    values: _onp.ndarray,
) -> tuple[int, ...]:
    """Validate inputs for interpn and return the implied values shape.

    Checks that each axis in points is 1D and that values has the correct
    shape.

    Returns:
        The implied values shape derived from points.

    Raises:
        ValueError: If points axes are not 1D or values shape is wrong.
    """
    for points_axis in points:
        points_axis = array(points_axis)
        if not len(points_axis.shape) == 1:
            raise ValueError(
                "`points` must consist of a tuple of 1D ndarrays defining the coordinates of each axis."
            )

    implied_values_shape = tuple(len(points_axis) for points_axis in points)
    if not values.shape == implied_values_shape:
        raise ValueError(
            f"""
        The shape of `values` should be {implied_values_shape}.
        """
        )

    return implied_values_shape


def interpn(
    points: tuple[_onp.ndarray],
    values: _onp.ndarray,
    xi: _onp.ndarray,
    method: Literal["linear", "nearest"] = "linear",
    bounds_error=True,
    fill_value=_onp.nan,
) -> _onp.ndarray:
    """
    Performs multidimensional interpolation on regular grids. Analogue to scipy.interpolate.interpn().

    See syntax here: https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interpn.html

    Args:

        points: The points defining the regular grid in n dimensions. Tuple of coordinates of each axis. Shapes (m1,
        ), ..., (mn,)

        values: The data on the regular grid in n dimensions. Shape (m1, ..., mn)

        xi: The coordinates to sample the gridded data at. (..., ndim)

        method: The method of interpolation to perform. one of:

            * "linear" (Note: continuous, but its derivative is discontinuous at the grid nodes)

            * "nearest" (Note: NOT differentiable. Fast.)

        bounds_error: If True, when interpolated values are requested outside of the domain of the input data,
        a ValueError is raised. If False, then fill_value is used.

        fill_value: If provided, the value to use for points outside of the interpolation domain. If None,
        values outside the domain are extrapolated, as in scipy.interpolate.interpn.

    Returns: Interpolated values at input coordinates.

    Raises:
        ValueError: If ``method`` is not "linear" or "nearest", or if the inputs are inconsistent.
    """
    implied_values_shape = _validate_interpn_inputs(points, values)

    if method not in ("linear", "nearest"):
        raise ValueError(
            f"{method=!r} is not a valid option. Valid options are: 'linear', 'nearest'."
        )

    xi = _onp.array(xi).reshape((-1, len(implied_values_shape)))
    return _interpolate.interpn(
        points=points,
        values=values,
        xi=xi,
        method=method,
        bounds_error=bounds_error,
        fill_value=fill_value,
    )
