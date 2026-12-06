# SPDX-License-Identifier: EUPL-1.2 AND MIT
# Copyright (c) 2026 EUROCONTROL
#
# Portions derived from AeroSandbox (https://github.com/peterdsharpe/AeroSandbox)
# Copyright (c) 2019-2023 Peter Sharpe - MIT License (see LICENSES/MIT-aerosandbox.txt)

"""
Monadic (single argument) arithmetic operations.

Provides NumPy-like arithmetic functions (sum, mean, product, abs) that work
with NumPy arrays, JAX arrays, and PyTorch tensors.
"""

from __future__ import annotations


__all__ = [
    "abs",
    "cbrt",
    "mean",
    "prod",
    "sqrt",
    "sum",
]

from typing import TYPE_CHECKING

from openleaf.performance.numpy.backends import get_array_namespace


if TYPE_CHECKING:
    from openleaf.performance.utils.types import ArrayScalarLike


def sum(x: ArrayScalarLike, axis: int | None = None) -> ArrayScalarLike:
    """Sum of array elements over a given axis.

    Args:
        x: Input array.
        axis: Axis along which to sum. None means all elements.

    Returns:
        Sum of elements.

    See Also:
        https://numpy.org/doc/stable/reference/generated/numpy.sum.html
    """
    # Use Array API for NumPy/PyTorch/CuPy/JAX
    xp = get_array_namespace(x)
    return xp.sum(x, axis=axis)


def mean(x: ArrayScalarLike, axis: int | None = None) -> ArrayScalarLike:
    """Compute the arithmetic mean along the specified axis.

    Args:
        x: Input array.
        axis: Axis along which to compute mean. None means all elements.

    Returns:
        Mean of elements.

    See Also:
        https://numpy.org/doc/stable/reference/generated/numpy.mean.html
    """
    # Use Array API for NumPy/PyTorch/CuPy/JAX
    xp = get_array_namespace(x)
    return xp.mean(x, axis=axis)


def abs(x: ArrayScalarLike) -> ArrayScalarLike:
    """Calculate absolute value element-wise.

    Args:
        x: Input array or scalar.

    Returns:
        Absolute values of the input.

    See Also:
        https://numpy.org/doc/stable/reference/generated/numpy.abs.html
    """
    # Use Array API for NumPy/PyTorch/CuPy/JAX
    xp = get_array_namespace(x)
    return xp.abs(x)


def prod(x: ArrayScalarLike, axis: int | None = None) -> ArrayScalarLike:
    """Return the product of array elements over a given axis.

    Args:
        x: Input array.
        axis: Axis along which to compute product. None means all elements.

    Returns:
        Product of elements.

    See Also:
        https://numpy.org/doc/stable/reference/generated/numpy.prod.html
    """
    # Use Array API for NumPy/PyTorch/CuPy/JAX
    xp = get_array_namespace(x)
    return xp.prod(x, axis=axis)


def sqrt(x: ArrayScalarLike) -> ArrayScalarLike:
    """Calculate the non-negative square-root element-wise.

    Args:
        x: Input array or scalar (must be non-negative).

    Returns:
        Square root of the input, element-wise.

    See Also:
        https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html
    """
    # Use Array API for NumPy/PyTorch/CuPy/JAX
    xp = get_array_namespace(x)
    return xp.sqrt(x)


def cbrt(x: ArrayScalarLike) -> ArrayScalarLike:
    """Calculate the cube root element-wise.

    Works with both positive and negative inputs.

    Args:
        x: Input array or scalar.

    Returns:
        Cube root of the input, element-wise.

    See Also:
        https://numpy.org/doc/stable/reference/generated/numpy.cbrt.html
    """
    # Array API doesn't have cbrt; use sign * |x|^(1/3) for all backends
    xp = get_array_namespace(x)
    return xp.sign(x) * xp.pow(xp.abs(x), 1.0 / 3.0)
