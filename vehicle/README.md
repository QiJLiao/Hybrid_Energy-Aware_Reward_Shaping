# Vehicle Experiments

This directory contains the H-EARS controller for the TruckSim vehicle
experiments reported in Section V of the paper.

## TruckSim licence

TruckSim is a commercial vehicle dynamics software by Mechanical
Simulation Corporation.  The `.cpar` configuration files (which encode
the vehicle model, road geometry, and test scenarios) are **not
included** in this repository because they are proprietary data.

To reproduce the vehicle experiments you need:
1. A licensed TruckSim installation (v2023.1 or later tested).
2. The TruckSim Python co-simulation API (`trucksim_api`), available
   from Mechanical Simulation.
3. A `.cpar` file that matches the vehicle described in Section V-A
   (two-axle truck, m = 2100 kg, Iz = 4116 kg·m²).

## File overview

| File | Description |
|------|-------------|
| `rl_controller.py` | H-EARS SAC upper-level controller |
| `mpc_interface.py` | MPC lower-level controller template |
| `../hears/energy/vehicle.py` | Energy and task potential functions |

## Quick start (once TruckSim is configured)

```python
from vehicle.rl_controller import H_EARS_RL_Controller
from vehicle.mpc_interface  import MPCController
from your_trucksim_env import TruckSimEnv   # your wrapper

env    = TruckSimEnv(cpar_path="your_vehicle.cpar")
agent  = H_EARS_RL_Controller()
agent.train(env, episodes=500, seed=12345)
```

## Approximation levels (delta_mode)

The `energy_fn` in `../hears/energy/vehicle.py` accepts a `delta_mode`
argument that controls the energy model completeness, matching the
experiments in Table IX:

| `delta_mode` | epsilon_approx | Included terms |
|---|---|---|
| `10` | ~10 % | translational + yaw + sideslip + tyre deformation |
| `15` | ~15 % | translational + yaw (reference model) |
| `30` | ~30 % | translational only |
