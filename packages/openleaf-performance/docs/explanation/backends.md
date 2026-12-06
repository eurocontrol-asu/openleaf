# Multi-backend dispatch

`openleaf-performance` supports three array backends through a unified dispatch
layer in the `numpy/` module. Code written against this layer works unchanged
with any supported backend.

## Supported backends

| Backend | Import | Use case |
|---|---|---|
| NumPy | `numpy` | General analysis, data processing |
| JAX | `jax.numpy` | Automatic differentiation, JIT compilation, GPU acceleration |
| PyTorch | `torch` | Automatic differentiation, GPU acceleration, ML integration |

## How dispatch works

Every math function in `openleaf.performance.numpy` (e.g., `sqrt`, `where`,
`sin`, `clip`) calls `get_array_namespace(*arrays)` (built on
`array-api-compat`), which returns the namespace of its inputs (`numpy`,
`jax.numpy`, `torch`). The function then calls the standard method on that
namespace.

Python scalars, NumPy scalars and Enums are ignored when the namespace is
chosen, so mixing them with JAX arrays or PyTorch tensors keeps the result on
that backend. `where` and `clip` first promote NumPy operands to the backend
of the other operands; `maximum` and `minimum` do so for PyTorch only, so
mixing a JAX array with a NumPy array there raises a `TypeError` (convert the
NumPy operand with `jax.numpy.asarray` first).

```
Input arrays
    |
    +-- get_array_namespace() --> xp.sqrt, xp.where, ...
            |
            +-- numpy.ndarray   --> numpy
            +-- jax.Array       --> jax.numpy
            +-- torch.Tensor    --> torch
            +-- int/float       --> numpy (default)
```

Because all physics and model code uses `openleaf.performance.numpy` as a
drop-in replacement for NumPy, switching backend requires no code changes
in the model layer -- only the input types change.

## When to use which backend

| Scenario | Backend | Why |
|---|---|---|
| Batch analysis of flight data | NumPy | Fast, no dependencies beyond NumPy |
| Gradient-based optimization and estimation | JAX or PyTorch | Automatic differentiation through the models |
| Large-scale GPU computation | JAX or PyTorch | Hardware acceleration, JIT compilation |
| ML pipeline integration | PyTorch | Native tensor interop with PyTorch models |

## Interpolation

`interp` and `interpn` are NumPy/SciPy functions: they accept NumPy inputs and
return NumPy arrays, and they are not traced by `jax.jit` or differentiated by
JAX or PyTorch.

| Function | Methods | Implementation |
|---|---|---|
| `interp` | linear | `numpy.interp` |
| `interpn` | `linear`, `nearest` | `scipy.interpolate.interpn` |

See [Interpolation reference](../reference/interpolation.md) for the full API.
