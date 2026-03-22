import numpy as np


def energy_fn(state: np.ndarray, mass: float = 8.9, inertia: float = 0.3, g: float = 9.81) -> float:
    """Mechanical energy for Humanoid-v5.

    State layout (Humanoid-v5, 348-dim):
        state[0]     : torso z-position (height)
        state[1]     : torso x-position
        state[185:188]: centre-of-mass linear velocity
        state[188:191]: centre-of-mass angular velocity
    """
    height = float(state[0])
    v = state[185:188]
    w = state[188:191]

    ke_lin = 0.5 * mass * float(np.dot(v, v))
    ke_ang = 0.5 * inertia * float(np.dot(w, w))
    pe = mass * g * height
    return ke_lin + ke_ang + pe


def task_fn(state: np.ndarray, w_task: float = 0.1) -> float:
    """Task potential for Humanoid-v5: forward progress."""
    return w_task * float(state[1])
