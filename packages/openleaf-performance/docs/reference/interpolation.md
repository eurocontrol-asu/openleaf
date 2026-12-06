# Interpolation Reference

## `interpn`

```python
from openleaf.performance.numpy.interpolate import interpn
```

Performs multidimensional interpolation on regular grids by delegating to
[`scipy.interpolate.interpn`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interpn.html).

### Signature

```python
def interpn(
    points: tuple[ndarray],
    values: ndarray,
    xi: ndarray,
    method: Literal["linear", "nearest"] = "linear",
    bounds_error: bool = True,
    fill_value: float = nan,
) -> ndarray
```

### Parameters

| Parameter | Type | Description |
|---|---|---|
| `points` | `tuple[ndarray]` | Coordinates of each grid axis. Shapes `(m1,), ..., (mn,)` |
| `values` | `ndarray` | Data on the regular grid. Shape `(m1, ..., mn)` |
| `xi` | `ndarray` | Coordinates to sample at. Shape `(..., ndim)`; reshaped to `(-1, ndim)` |
| `method` | `str` | `"linear"` or `"nearest"`; any other value raises `ValueError` |
| `bounds_error` | `bool` | Raise `ValueError` for out-of-bounds xi (default `True`) |
| `fill_value` | `float \| None` | Value for out-of-bounds points. `None` extrapolates, as in SciPy |

### Methods

- **`"linear"`** — Continuous, with a derivative that is discontinuous at the grid nodes.
- **`"nearest"`** — Piecewise constant, not differentiable.

## `interp`

```python
from openleaf.performance.numpy.interpolate import interp
```

One-dimensional linear interpolation; identical to
[`numpy.interp`](https://numpy.org/doc/stable/reference/generated/numpy.interp.html).
