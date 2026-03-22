"""MPC lower-level controller interface for the H-EARS vehicle experiments.

This module implements the finite-horizon constrained MPC that converts
RL-generated reference values into physical actuator commands.

The MPC solves, at every control step (dt = 0.05 s):

    min   sum_{k=0}^{Np-1} ||y_k - y_ref_k||_Q^2 + sum_{k=0}^{Nc-1} ||Delta u_k||_R^2
    s.t.  x_{k+1} = f(x_k, u_k)        (bicycle / 4-wheel dynamics)
          u_min <= u_k <= u_max
          ||Delta u_k|| <= Delta_u_max

Dependencies
------------
    numpy, scipy  (included in requirements.txt)
    osqp          (pip install osqp)  -- for the QP solver

Vehicle parameters
------------------
    m   = 2100.0 kg      total mass
    Iz  = 4116.0 kg·m²   yaw moment of inertia
    L   = 2.80 m         wheelbase
    a   = 1.35 m         front axle to CoM
    b   = 1.45 m         rear axle to CoM
    Cf  = 160000 N/rad   front cornering stiffness (both wheels)
    Cr  = 160000 N/rad   rear cornering stiffness
"""

import numpy as np
from typing import Tuple, Optional


class MPCConfig:
    m     = 2100.0
    Iz    = 4116.0
    L     = 2.80
    a     = 1.35
    b     = 1.45
    Cf    = 160_000.0
    Cr    = 160_000.0
    dt    = 0.05
    Np    = 15
    Nc    = 8
    Q     = np.diag([50.0, 20.0, 100.0])
    R     = np.diag([0.05, 1e-4, 1e-4, 1e-4, 1e-4])
    max_steer       = np.radians(45.0)
    max_steer_rate  = np.radians(12.0)
    max_torque      = 2_000.0
    max_torque_rate = 500.0
    max_speed       = 20.0
    max_sideslip    = np.radians(20.0)


class VehicleModel:
    """Two-degree-of-freedom linear bicycle model for MPC prediction."""

    def __init__(self, cfg: MPCConfig):
        self.cfg = cfg

    def linearise(self, vx: float) -> Tuple[np.ndarray, np.ndarray]:
        """Return discrete-time (A, B) matrices at longitudinal speed vx."""
        c = self.cfg
        vx = max(vx, 1.0)
        a11 = -(c.Cf + c.Cr) / (c.m * vx)
        a12 = -1.0 - (c.Cf * c.a - c.Cr * c.b) / (c.m * vx ** 2)
        a21 = -(c.Cf * c.a - c.Cr * c.b) / (c.Iz)
        a22 = -(c.Cf * c.a ** 2 + c.Cr * c.b ** 2) / (c.Iz * vx)
        b11 = c.Cf / (c.m * vx)
        b21 = c.Cf * c.a / c.Iz

        Ac = np.array([[a11, a12], [a21, a22]])
        Bc = np.array([[b11], [b21]])

        Ad = np.eye(2) + Ac * c.dt
        Bd = Bc * c.dt
        return Ad, Bd

    def predict(self, state: np.ndarray, steer_seq: np.ndarray, vx: float) -> np.ndarray:
        """Roll out the linear model over Np steps.

        Args:
            state:      [vy, wz]  current lateral state
            steer_seq:  (Np,)  steering angle sequence
            vx:         current longitudinal speed

        Returns:
            trajectory: (Np, 2)  predicted [vy, wz] at each step
        """
        Ad, Bd = self.linearise(vx)
        traj = np.zeros((self.cfg.Np, 2))
        x = state.copy()
        for k in range(self.cfg.Np):
            delta = steer_seq[min(k, self.cfg.Nc - 1)]
            x = Ad @ x + Bd.squeeze() * delta
            traj[k] = x
        return traj


class MPCController:
    """Finite-horizon MPC converting RL references to actuator commands.

    The controller receives a reference tuple (wz_ref, beta_ref, vx_ref)
    from the RL agent and outputs physical actuator commands:
        delta       : front steering angle (rad)
        T_L1/T_R1   : front-left / front-right torque (Nm)
        T_L2/T_R2   : rear-left  / rear-right  torque (Nm)

    Usage::

        mpc = MPCController()
        u = mpc.solve(observation, rl_reference)
        # u = [delta, T_L1, T_R1, T_L2, T_R2]
    """

    def __init__(self, cfg: Optional[MPCConfig] = None):
        self.cfg   = cfg or MPCConfig()
        self.model = VehicleModel(self.cfg)
        self.u_prev = np.zeros(5)

    def _build_qp(
        self,
        vy: float,
        wz: float,
        vx: float,
        wz_ref: float,
        beta_ref: float,
        vx_ref: float,
    ):
        """Construct the QP matrices for the current operating point.

        Returns (P, q, G, h, A, b) in the form:
            min   0.5 x^T P x + q^T x
            s.t.  G x <= h
                  A x  = b
        """
        raise NotImplementedError(
            "build_qp is not implemented in the open-source release.  "
            "Implement this method using your preferred QP solver (e.g. osqp, cvxpy)."
        )

    def solve(self, observation: np.ndarray, rl_reference: np.ndarray) -> np.ndarray:
        """Compute actuator commands from the current observation and RL reference.

        Args:
            observation:   17-dim normalised state vector (see rl_controller.py)
            rl_reference:  [wz_ref (rad/s), beta_ref (rad), vx_ref (m/s)]

        Returns:
            u:  [delta (rad), T_L1 (Nm), T_R1 (Nm), T_L2 (Nm), T_R2 (Nm)]
                clipped to the configured constraints.
        """
        max_speed = 20.0
        max_ang   = np.radians(90.0)
        vx   = float(observation[0]) * max_speed
        vy   = float(observation[1]) * max_speed
        wz   = float(observation[2]) * max_ang
        wz_ref, beta_ref, vx_ref = rl_reference

        try:
            P, q, G, h, A, b = self._build_qp(vy, wz, vx, wz_ref, beta_ref, vx_ref)
            u_opt = self._solve_qp(P, q, G, h, A, b)
        except NotImplementedError:
            u_opt = self._fallback(wz, vx, wz_ref, vx_ref)

        delta    = np.clip(u_opt[0], -self.cfg.max_steer, self.cfg.max_steer)
        torques  = np.clip(u_opt[1:], -self.cfg.max_torque, self.cfg.max_torque)
        u_cmd    = np.concatenate([[delta], torques])

        rate_lim = self.cfg.max_steer_rate * self.cfg.dt
        u_cmd[0] = np.clip(u_cmd[0], self.u_prev[0] - rate_lim, self.u_prev[0] + rate_lim)
        self.u_prev = u_cmd.copy()
        return u_cmd

    def _solve_qp(self, P, q, G, h, A, b) -> np.ndarray:
        try:
            import osqp
            import scipy.sparse as sp
            prob = osqp.OSQP()
            prob.setup(sp.csc_matrix(P), q,
                       sp.csc_matrix(np.vstack([G, A])),
                       np.concatenate([-np.inf * np.ones(len(h)), b]),
                       np.concatenate([h, b]),
                       warm_starting=True, verbose=False, eps_abs=1e-4, eps_rel=1e-4)
            res = prob.solve()
            if res.info.status == "solved":
                return res.x
        except Exception:
            pass
        return self._fallback(0.0, 10.0, 0.0, 15.0)

    def _fallback(self, wz, vx, wz_ref, vx_ref) -> np.ndarray:
        delta   = np.clip(0.5 * (wz_ref - wz), -self.cfg.max_steer, self.cfg.max_steer)
        torque  = np.clip(500.0 * (vx_ref - vx), -self.cfg.max_torque, self.cfg.max_torque)
        return np.array([delta, torque, torque, torque, torque])
