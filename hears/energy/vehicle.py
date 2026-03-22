import numpy as np


_CHAR_E = 0.5 * 2100.0 * 20.0 ** 2
_CHAR_ANG_E = 0.5 * 4116.0 * np.radians(10.0) ** 2


def energy_fn(
    state: np.ndarray,
    mass: float = 2100.0,
    Iz: float = 4116.0,
    max_speed: float = 20.0,
    max_ang_rate: float = np.radians(90.0),
    target_speed: float = 15.0,
    delta_mode: int = 15,
) -> float:
    """Normalised mechanical energy for the vehicle domain.

    State layout (17-dim, normalised):
        state[0]: vx / max_speed
        state[1]: vy / max_speed
        state[2]: yaw rate / max_ang_rate
        state[3]: sideslip angle / pi

    delta_mode controls approximation level (epsilon_approx):
        15  -> reference model: translational + yaw kinetic energy  (epsilon ~15%)
        10  -> adds pitch/roll and tyre terms                        (epsilon ~10%)
        30  -> translational kinetic energy only                     (epsilon ~30%)
    """
    vx = state[0] * max_speed
    vy = state[1] * max_speed
    wz = state[2] * max_ang_rate
    beta = state[3] * np.pi

    ke_lin = 0.5 * mass * (vx ** 2 + vy ** 2) / _CHAR_E
    ke_ang = 0.5 * Iz * wz ** 2 / _CHAR_ANG_E
    speed_err = 0.5 * ((vx - target_speed) / target_speed) ** 2

    if delta_mode >= 30:
        return ke_lin + speed_err
    if delta_mode >= 15:
        return ke_lin + ke_ang + speed_err

    sideslip = 2.0 * beta ** 2
    return ke_lin + ke_ang + sideslip + speed_err


def task_fn(
    state: np.ndarray,
    w_task: float = 0.45,
    max_speed: float = 20.0,
    max_ang_rate: float = np.radians(90.0),
    target_speed: float = 15.0,
) -> float:
    """Task potential for vehicle domain."""
    vx = state[0] * max_speed
    vy = state[1] * max_speed
    wz = state[2] * max_ang_rate
    beta = state[3] * np.pi
    sin_yaw = float(state[15])
    cos_yaw = float(state[16])
    yaw = np.arctan2(sin_yaw, cos_yaw)

    tracking = 10.0 * np.exp(-0.5 * vy ** 2)
    stability = 5.0 * np.exp(-3.0 * (beta ** 2 + 0.5 * wz ** 2))
    heading = 3.0 * np.exp(-5.0 * yaw ** 2)
    speed = 4.0 * np.exp(-0.05 * (vx - target_speed) ** 2)
    progress = np.clip(state[14] * 50.0 / 100.0, 0.0, 1.0) * 10.0

    return w_task * (
        0.35 * tracking + 0.25 * stability + 0.15 * heading + 0.15 * speed + 0.10 * progress
    )
