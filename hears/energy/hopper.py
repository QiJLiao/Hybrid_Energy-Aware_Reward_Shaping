import numpy as np


def energy_fn(state: np.ndarray, mass: float = 6.0, inertia: float = 0.05, g: float = 9.81) -> float:
    """Mechanical energy for Hopper-v5.

    State layout (Hopper-v5, 11-dim):
        state[0]   : torso z-position (height)
        state[1]   : torso x-position
        state[2:5] : joint angles
        state[5:7] : linear velocity (vx, vz)
        state[7:10]: angular velocity
    """
    height = state[0]
    lin_vel = state[5:7]
    ang_vel = state[7:10]
    angles = state[2:5]

    ke_lin = 0.5 * mass * float(np.dot(lin_vel, lin_vel))
    ke_ang = 0.5 * inertia * float(np.dot(ang_vel, ang_vel))
    pe = mass * g * height
    posture = 0.1 * float(np.dot(angles, angles))
    return ke_lin + ke_ang + pe + posture


def task_fn(state: np.ndarray, w_task: float = 0.5) -> float:
    """Task potential for Hopper-v5: forward progress (sqrt transform)."""
    x = float(state[1])
    return w_task * np.sqrt(max(0.0, x))
