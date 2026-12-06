# OpenLeaf Examples

This directory contains examples that show the OpenLeaf performance models
applied to a real flight, on the NumPy, PyTorch and JAX backends.

## Prerequisites

### Install Dependencies

```bash
uv sync --all-groups --all-packages
```

### Data Requirements

The examples use the sample flight data in `data/`:
- `flight_data.json` - ADS-B trajectory (B738, ~1100 km flight)
- `met.npz` - Meteorological data (temperature, wind profiles)

### BADA License (Optional)

For BADA3 and BADA4 models, you need a license from EUROCONTROL:
1. Request a license at https://www.eurocontrol.int/model/bada
2. Point the `OPENLEAF_BADA3_PATH` / `OPENLEAF_BADA4_PATH` environment
   variables at your licensed data directories (see Troubleshooting below)

Without BADA data, use `--model ps` or `--model openap`.

## Examples Overview

| Example | Backend | Description |
|---------|---------|-------------|
| `02_fuel_flow_estimation.py` | NumPy | Compute fuel flow along a trajectory (vectorized) |
| `05_fleet_mass_gpu.py` | PyTorch | Estimate takeoff mass for a fleet of flights by gradient descent |
| `06_jax_parametric.py` | JAX | JIT-compiled, vectorised parametric cruise simulations |

## Running the Examples

### Fuel Flow Estimation

Computes thrust (Total Energy Model) and fuel flow along the whole flight.

```bash
# OpenAP (default) or Poll-Schumann (open-source)
uv run python examples/02_fuel_flow_estimation.py --model openap
uv run python examples/02_fuel_flow_estimation.py --model ps

# BADA3 / BADA4 (requires EUROCONTROL license)
uv run python examples/02_fuel_flow_estimation.py --model bada3
uv run python examples/02_fuel_flow_estimation.py --model bada4
```

Options: `--model openap|ps|bada3|bada4`, `--data PATH` (flight_data.json),
`--met PATH` (met.npz), `--mass VALUE` (kg), `--save-plot PATH`.

### Fleet Mass Estimation (PyTorch)

Estimates takeoff mass for many flights at once by backpropagating through
a forward TEM simulation on batched tensors.

```bash
uv run python examples/05_fleet_mass_gpu.py
uv run python examples/05_fleet_mass_gpu.py --fleet-size 1000
uv run python examples/05_fleet_mass_gpu.py --fleet-size 10000 --device cuda
```

### Parametric Cruise Simulation (JAX)

Runs a grid of cruise simulations over mass, range and cost index with
`jax.jit` and `jax.vmap`.

```bash
uv run python examples/06_jax_parametric.py
uv run python examples/06_jax_parametric.py --grid-size 1000
```

## Paper Experiments

The experiments of the OpenLeaf paper are described in
[`../experiments/README.md`](../experiments/README.md). BADA-derived reference
outputs are not redistributed in this repository. The mass estimation, cost
index and optimal altitude experiments were run with the CasADi backend, which
has since been removed; the last revision that contains it and the examples
`01_mass_estimation.py`, `03_cost_index_estimation.py` and
`04_vertical_profile_optimisation.py` is commit `5e3b2e6`.

## Model Comparison

| Model | License | Use Case |
|-------|---------|----------|
| PS | Open (pycontrails) | Cruise analysis, contrails |
| OpenAP | Open | General estimation |
| BADA3 | EUROCONTROL | ATM simulation |
| BADA4 | EUROCONTROL | High-fidelity analysis |

## Troubleshooting

### "BADA data file not found"

Install BADA data from EUROCONTROL and set the path:
```bash
export OPENLEAF_BADA3_PATH=/path/to/bada3/data
export OPENLEAF_BADA4_PATH=/path/to/bada4/data
```

## Citation

If you use these examples in your research, please cite:

```bibtex
@inproceedings{dalmau2026openleaf,
  author    = {Dalmau, Ramon and Jarry, Gabriel and Very, Philippe},
  title     = {OpenLeaf: A Unified, Vectorized and Differentiable Framework for Aircraft Performance Modelling},
  booktitle = {US-Europe Air Transportation Research \& Development Symposium},
  address   = {Delft, Netherlands},
  year      = {2026}
}
```
