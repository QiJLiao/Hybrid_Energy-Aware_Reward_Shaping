# H-EARS: Hybrid Energy-Aware Reward Shaping

Official implementation of **"Hybrid Energy-Aware Reward Shaping: A Unified Lightweight Physics-Guided Methodology for Policy Optimization"** (Neurocomputing, under review, NEUCOM-D-26-00835).

> **Authors:** Qijun Liao, Jue Yang, Yiting Kang, Xinxin Zhao, Yong Zhang, Mingan Zhao  
> **Affiliation:** University of Science and Technology Beijing; Jiangsu XCMG Construction Machinery Research Institute

---

## Overview

H-EARS encodes dominant mechanical energy terms as reward potentials, providing physics-guided policy learning without modifying the underlying RL algorithm:

```
R_HEARS = R + γ·Φ(s') − Φ(s) − λ·E(a)

Φ(s) = α_task·Φ_task(s) + α_energy·Φ_energy(s)
Φ_energy(s) = −E(q, q̇)        (mechanical energy as potential)
E(a) = ½·aᵀQa                 (per-step control energy)
```

Key properties:
- **O(n) per-step cost** — only dominant energy terms are computed analytically
- **Plug-and-play** — wraps any Gymnasium environment; no algorithm modification
- **Theoretical guarantees** — gradient enrichment (Theorem II.3), convergence (Theorem II.5), approximation bounds (Lemma II.7)

---

## Installation

```bash
git clone https://github.com/QiJLiao/Hybrid_Energy-Aware_Reward_Shaping.git
cd Hybrid_Energy-Aware_Reward_Shaping
pip install -e ".[mujoco]"
```

**Hardware used in paper:** NVIDIA RTX A5000 (24 GB), CUDA 11.8  
**Software:** Python 3.10, PyTorch 1.13, Gymnasium 0.29, MuJoCo 3.0

---

## Quick start

```bash
# SAC + H-EARS on Ant-v5 (default hyperparameters from Table VIII)
python train.py --env ant --algo sac

# TD3 on Hopper-v5
python train.py --env hopper --algo td3

# Vanilla SAC baseline (no H-EARS)
python train.py --env ant --algo sac --alpha_energy 0 --alpha_task 0 --lam 0

# Monitor training
tensorboard --logdir logs/
```

Supported environments: `ant` · `hopper` · `lunarlander` · `humanoid`  
Supported algorithms:    `sac` · `td3` · `ppo` · `ddpg`

---

## Hyperparameters (Table VIII)

| Environment | α_task | α_energy | λ |
|---|---|---|---|
| Ant-v5 | 0.005 | 0.030 | 0.0100 |
| Hopper-v5 | 0.500 | 0.001 | 0.0005 |
| LunarLander-v3 | 0.500 | 0.001 | 0.0100 |
| Humanoid-v5 | 0.100 | 0.001 | 0.0001 |

---

## Reproduce paper results

```bash
# Table III: SAC+H-EARS vs SAC, 5 seeds, Ant and Hopper
bash scripts/reproduce_table3.sh
```

Fixed seeds: `[12345, 22345, 32345, 42345, 52345]`

---

## Using H-EARS as a wrapper

```python
import gymnasium as gym
from hears.wrapper import HEARSWrapper
from hears.energy  import ant_energy, ant_task

env = HEARSWrapper(
    gym.make("Ant-v5"),
    energy_fn    = ant_energy,
    task_fn      = ant_task,
    alpha_energy = 0.03,
    alpha_task   = 0.005,
    lam          = 0.01,
    gamma        = 0.99,
)

obs, info = env.reset()
obs, reward, te, tr, info = env.step(env.action_space.sample())
# info["hears"] contains: original_reward, shaping, control_penalty
```

Adding H-EARS to your own algorithm takes **3 lines**: create the wrapper, pass it to your agent, and use `info["hears"]["original_reward"]` for evaluation.

---

## Vehicle experiments (TruckSim)

See [`vehicle/README.md`](vehicle/README.md).  
TruckSim requires a commercial licence; this repository provides the RL controller, MPC interface, and energy functions.

---

## Repository structure

```
H-EARS/
├── hears/
│   ├── wrapper.py            # HEARSWrapper (core module)
│   └── energy/
│       ├── ant.py            # Ant-v5 energy & task functions
│       ├── hopper.py
│       ├── lunarlander.py
│       ├── humanoid.py
│       └── vehicle.py        # Vehicle domain
├── algorithms/
│   ├── sac.py                # SAC
│   ├── td3.py                # TD3
│   ├── ppo.py                # PPO
│   └── ddpg.py               # DDPG
├── vehicle/
│   ├── rl_controller.py      # H-EARS SAC for TruckSim
│   ├── mpc_interface.py      # MPC lower-level controller
│   └── README.md
├── train.py                  # Unified training entry point
├── scripts/
│   └── reproduce_table3.sh
├── setup.py
└── requirements.txt
```

---

## Citation

```bibtex
@article{liao2026hears,
  title   = {Hybrid Energy-Aware Reward Shaping: A Unified Lightweight
             Physics-Guided Methodology for Policy Optimization},
  author  = {Liao, Qijun and Yang, Jue and Kang, Yiting and Zhao, Xinxin
             and Zhang, Yong and Zhao, Mingan},
  journal = {Neurocomputing},
  year    = {2026},
  note    = {Under review, NEUCOM-D-26-00835}
}
```

---

## Licence

MIT
