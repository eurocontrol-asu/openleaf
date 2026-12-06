# SPDX-License-Identifier: EUPL-1.2 AND MIT
# Copyright (c) 2026 EUROCONTROL
#
# Portions derived from AeroSandbox (https://github.com/peterdsharpe/AeroSandbox)
# Copyright (c) 2019-2023 Peter Sharpe - MIT License (see LICENSES/MIT-aerosandbox.txt)

"""
Array creation and manipulation functions.

Provides NumPy-like array operations that work with NumPy arrays,
JAX arrays, and PyTorch tensors.
"""

from __future__ import annotations


__all__ = [
    "array",
    "assert_equal_shape",
    "concatenate",
    "diag",
    "dstack",
    "empty_like",
    "full_like",
    "hstack",
    "length",
    "max",
    "min",
    "ones_like",
    "ravel",
    "reshape",
    "roll",
    "stack",
    "tile",
    "vstack",
    "zeros_like",
]

from typing import TYPE_CHECKING
from typing import Literal

import numpy as _onp

from openleaf.performance.numpy.backends import Backend
from openleaf.performance.numpy.backends import get_array_namespace
from openleaf.performance.numpy.backends import is_torch_type


if TYPE_CHECKING:
    from collections.abc import Sequence

# Type aliases for numpy order parameters
_OrderCF = Literal["C", "F"]
_OrderKACF = Literal["K", "A", "C", "F"]


def _get_torch():
    """Lazy import PyTorch."""
    return Backend.TORCH.module


def array(array_like, dtype=None):
    """
    Initializes a new array. Returns PyTorch tensors unchanged, stacks nested
    PyTorch tensors, and otherwise creates a NumPy array.

    See syntax here: https://numpy.org/doc/stable/reference/generated/numpy.array.html
    """
    if is_torch_type(array_like, recursive=False):
        # If given a PyTorch tensor, return it
        return array_like

    # Check for PyTorch tensors in nested structure
    if is_torch_type(array_like, recursive=True):
        torch = _get_torch()
        # Convert nested structure to tensor
        if isinstance(array_like, (list, tuple)):
            return torch.stack([array(x) for x in array_like])
        return torch.tensor(array_like, dtype=dtype)

    # No PyTorch types - use NumPy
    return _onp.array(array_like, dtype=dtype)


def concatenate(arrays: Sequence, axis: int = 0):
    """
    Join a sequence of arrays along an existing axis.

    See syntax here: https://numpy.org/doc/stable/reference/generated/numpy.concatenate.html
    """
    # Use Array API for NumPy/PyTorch/CuPy/JAX
    xp = get_array_namespace(*arrays)
    return xp.concat(arrays, axis=axis)


def stack(arrays: Sequence, axis: int = 0):
    """
    Join a sequence of arrays along a new axis.

    See syntax here: https://numpy.org/doc/stable/reference/generated/numpy.stack.html
    """
    # Use Array API for NumPy/PyTorch/CuPy/JAX
    xp = get_array_namespace(*arrays)
    return xp.stack(arrays, axis=axis)


def hstack(arrays):
    """Stack arrays in sequence horizontally (column wise).

    Args:
        arrays: Sequence of arrays to stack.

    Returns:
        Stacked array.
    """
    if is_torch_type(arrays, recursive=True):
        torch = _get_torch()
        return torch.hstack(list(arrays))

    return _onp.hstack(arrays)


def vstack(arrays):
    """Stack arrays in sequence vertically (row wise).

    Args:
        arrays: Sequence of arrays to stack.

    Returns:
        Stacked array.
    """
    if is_torch_type(arrays, recursive=True):
        torch = _get_torch()
        return torch.vstack(list(arrays))

    return _onp.vstack(arrays)


def dstack(arrays):
    """Stack arrays in sequence depth wise (along third axis).

    Args:
        arrays: Sequence of arrays to stack.

    Returns:
        Stacked array.
    """
    if is_torch_type(arrays, recursive=True):
        torch = _get_torch()
        return torch.dstack(list(arrays))

    return _onp.dstack(arrays)


def length(array) -> int:
    """Return the length of an array-like object.

    An extension of len() that returns 1 for scalars and 0-d arrays.

    Args:
        array: Array-like object to get length of.

    Returns:
        Length of the array (1 for scalars).
    """
    try:
        if hasattr(array, "shape"):
            # Handle 0-dim arrays
            if len(array.shape) == 0:
                return 1
            return array.shape[0]
        return len(array)
    except TypeError:
        return 1


def diag(v, k=0):
    """
    Extract a diagonal or construct a diagonal array.

    See syntax here: https://numpy.org/doc/stable/reference/generated/numpy.diag.html
    """
    if is_torch_type(v, recursive=False):
        torch = _get_torch()
        return torch.diag(v, diagonal=k)

    return _onp.diag(v, k=k)


def roll(a, shift, axis: int | None = None):
    """
    Roll array elements along a given axis.

    See syntax here: https://numpy.org/doc/stable/reference/generated/numpy.roll.html
    """
    # Use Array API for NumPy/PyTorch/CuPy/JAX
    xp = get_array_namespace(a)
    return xp.roll(a, shift, axis=axis)


def max(a, axis=None):
    """
    Return the maximum of an array or maximum along an axis.

    See syntax here: https://numpy.org/doc/stable/reference/generated/numpy.max.html
    """
    # Use Array API for NumPy/PyTorch/CuPy/JAX
    xp = get_array_namespace(a)
    return xp.max(a, axis=axis)


def min(a, axis=None):
    """
    Return the minimum of an array or minimum along an axis.

    See syntax here: https://numpy.org/doc/stable/reference/generated/numpy.min.html
    """
    # Use Array API for NumPy/PyTorch/CuPy/JAX
    xp = get_array_namespace(a)
    return xp.min(a, axis=axis)


def reshape(a, newshape, order: _OrderCF = "C"):
    """
    Gives a new shape to an array without changing its data.

    See syntax here: https://numpy.org/doc/stable/reference/generated/numpy.reshape.html
    """
    # Array API reshape doesn't support order parameter
    if order != "C":
        # Fall back to NumPy for non-C order
        return _onp.reshape(a, newshape, order=order)

    # Use Array API for NumPy/PyTorch/CuPy/JAX
    xp = get_array_namespace(a)
    if isinstance(newshape, int):
        newshape = (newshape,)
    return xp.reshape(a, newshape)


def ravel(a, order: _OrderCF = "C"):
    """
    Returns a contiguous flattened array.

    See syntax here: https://numpy.org/doc/stable/reference/generated/numpy.ravel.html
    """
    # Use reshape(-1) for Array API compatibility
    if order != "C":
        # Fall back to NumPy for non-C order
        return _onp.ravel(a, order=order)

    xp = get_array_namespace(a)
    return xp.reshape(a, (-1,))


def tile(A, reps):
    """
    Construct an array by repeating A the number of times given by reps.

    See syntax here: https://numpy.org/doc/stable/reference/generated/numpy.tile.html
    """
    # Use Array API for NumPy/PyTorch/CuPy/JAX
    xp = get_array_namespace(A)
    return xp.tile(A, reps)


def zeros_like(a, dtype=None, order: _OrderKACF = "K", subok: bool = True, shape=None):
    """Return an array of zeros with the same shape and type as a given array."""
    # Use Array API for NumPy/PyTorch/CuPy/JAX
    xp = get_array_namespace(a)
    return xp.zeros_like(a, dtype=dtype)


def ones_like(a, dtype=None, order: _OrderKACF = "K", subok: bool = True, shape=None):
    """Return an array of ones with the same shape and type as a given array."""
    # Use Array API for NumPy/PyTorch/CuPy/JAX
    xp = get_array_namespace(a)
    return xp.ones_like(a, dtype=dtype)


def empty_like(prototype, dtype=None, order: _OrderKACF = "K", subok: bool = True, shape=None):
    """Return a new array with the same shape and type as a given array."""
    # Use Array API for NumPy/PyTorch/CuPy/JAX
    xp = get_array_namespace(prototype)
    return xp.empty_like(prototype, dtype=dtype)


def full_like(a, fill_value, dtype=None, order: _OrderKACF = "K", subok: bool = True, shape=None):
    """Return a full array with the same shape and type as a given array."""
    # Use Array API for NumPy/PyTorch/CuPy/JAX
    xp = get_array_namespace(a)
    return xp.full_like(a, fill_value, dtype=dtype)


def assert_equal_shape(
    arrays: list[_onp.ndarray] | dict[str, _onp.ndarray],
) -> None:
    """
    Assert that all of the given arrays are the same shape.

    Args:
        arrays: The arrays to be evaluated. Can be provided as a list or
            a dictionary of name:array pairs.

    Raises:
        ValueError: If arrays have different shapes.
    """
    names: list[str] | None = None
    array_list: list[_onp.ndarray]

    if isinstance(arrays, dict):
        names = list(arrays.keys())
        array_list = list(arrays.values())
    else:
        array_list = arrays

    def get_shape(arr) -> tuple:
        try:
            return arr.shape
        except AttributeError:
            return ()

    shape = get_shape(array_list[0])

    for arr in array_list[1:]:
        if get_shape(arr) != shape:
            if names is None:
                raise ValueError("The given arrays do not have the same shape!")
            else:
                namelist = ", ".join(names)
                raise ValueError(f"The given arrays {namelist} do not have the same shape!")
