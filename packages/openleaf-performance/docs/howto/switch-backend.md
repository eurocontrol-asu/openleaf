# Switch backend

By default, `openleaf-performance` uses NumPy arrays. You can switch to JAX or
PyTorch by simply passing different array types as input. No configuration or
code changes are needed in the model layer.

## Use JAX for GPU acceleration

```python
import jax.numpy as jnp
from openleaf.performance.core import TrajectoryData
from openleaf.performance.models.openap import OpenAPModel

model = OpenAPModel("A320")

traj = TrajectoryData(
    {
        "altitude": jnp.array([10000.0, 10500.0]),
        "true_airspeed": jnp.array([230.0, 232.0]),
        "vertical_speed": jnp.array([5.0, 5.0]),
        "aircraft_mass": jnp.array([65000.0, 64900.0]),
        "acceleration": jnp.array([0.1, 0.1]),
    }
)

perf = traj.with_aircraft(model)
print(perf.fuel_flow)  # JAX array on GPU
```

## Use PyTorch for ML integration

```python
import torch
from openleaf.performance.core import TrajectoryData
from openleaf.performance.models.openap import OpenAPModel

model = OpenAPModel("A320")

traj = TrajectoryData(
    {
        "altitude": torch.tensor([10000.0, 10500.0]),
        "true_airspeed": torch.tensor([230.0, 232.0]),
        "vertical_speed": torch.tensor([5.0, 5.0]),
        "aircraft_mass": torch.tensor([65000.0, 64900.0]),
        "acceleration": torch.tensor([0.1, 0.1]),
    }
)

perf = traj.with_aircraft(model)
print(perf.fuel_flow)  # PyTorch tensor
```

## How dispatch works internally

The dispatch layer in `openleaf.performance.numpy` uses `array-api-compat` to
get the namespace of its inputs (NumPy, JAX, or PyTorch) at runtime.

This means you never need to change model code or configuration. The backend
is determined entirely by the types you pass in.

## Limitations

- **JAX**: Requires `jax` and `jaxlib` installed. JIT compilation adds
  overhead on first call. Enable 64-bit floats
  (`jax.config.update("jax_enable_x64", True)`) for results that match NumPy.
- **PyTorch**: Some operations may not support all dtypes (e.g., complex).
- **Interpolation**: `interp` and `interpn` are NumPy/SciPy functions and
  return NumPy arrays for any input type.

See [Multi-backend dispatch](../explanation/backends.md) for a deeper
explanation of the dispatch architecture.
