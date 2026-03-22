import numpy as np


def energy_fn(state: np.ndarray, mass: float = 14.0, inertia: float = 0.08, g: float = 9.81) -> float:
    """Mechanical energy for Ant-v5.

    State layout (Ant-v5, 243-dim):
        state[0]    : torso z-position (height)
        state[13:16]: linear velocity  (vx, vy, vz)
        state[16:19]: angular velocity (wx, wy, wz)
    """
    height = state[0]
    v = state[13:16]
    w = state[16:19]

    ke_lin = 0.5 * mass * float(np.dot(v, v))
    ke_ang = 0.5 * inertia * float(np.dot(w, w))
    pe = mass * g * height
    return ke_lin + ke_ang + pe


def task_fn(state: np.ndarray, w_task: float = 0.005) -> float:
    """Task potential for Ant-v5.

    The default Gymnasium Ant-v5 observation does not include x-position,
    so the task potential is zero by default.  Override w_task > 0 only if
    the environment is configured to include x-position in the observation.
    """
    return 0.0
