import numpy as np


def energy_fn(state: np.ndarray, mass: float = 1.0, inertia: float = 0.1, g: float = 1.6) -> float:
    """Mechanical energy proxy for LunarLander-v3.

    State layout (LunarLander-v3, 8-dim):
        state[0]: x position
        state[1]: y position (height)
        state[2]: x velocity
        state[3]: y velocity
        state[4]: angle
        state[5]: angular velocity
        state[6]: left leg contact
        state[7]: right leg contact
    """
    height = float(state[1])
    lin_vel = state[2:4]
    ang_vel = float(state[5])

    ke_lin = 0.5 * mass * float(np.dot(lin_vel, lin_vel))
    ke_ang = 0.5 * inertia * ang_vel ** 2
    pe = mass * g * height
    return ke_lin + ke_ang + pe


def task_fn(state: np.ndarray, w_task: float = 0.5) -> float:
    """Task potential for LunarLander-v3: proximity to landing pad."""
    x = float(state[0])
    y = float(state[1])
    angle = float(state[4])

    dist = np.sqrt(x ** 2 + y ** 2)
    return -w_task * (dist + 0.3 * abs(angle))
