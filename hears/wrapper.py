import numpy as np
import gymnasium as gym
from typing import Optional


class HEARSWrapper(gym.Wrapper):
    """Hybrid Energy-Aware Reward Shaping (H-EARS) Gymnasium wrapper.

    Applies potential-based reward shaping (PBRS) with a dual potential:
        R_HEARS = R + gamma * Phi(s') - Phi(s) - lambda * E(a)
    where
        Phi(s) = alpha_task * Phi_task(s) + alpha_energy * Phi_energy(s)
        Phi_energy(s) = -E_state(s)   (mechanical energy as potential)
        E(a)   = 0.5 * a^T Q a        (per-step control energy)

    Args:
        env:          A Gymnasium environment.
        energy_fn:    Callable (state -> float) returning the mechanical energy.
        task_fn:      Callable (state -> float) returning the task potential.
        alpha_energy: Weight for the energy potential.
        alpha_task:   Weight for the task potential.
        lam:          Action regularisation coefficient (lambda).
        gamma:        Discount factor (must match the RL algorithm's gamma).
    """

    def __init__(
        self,
        env: gym.Env,
        energy_fn,
        task_fn,
        alpha_energy: float = 0.01,
        alpha_task: float = 0.1,
        lam: float = 0.001,
        gamma: float = 0.99,
    ):
        super().__init__(env)
        self.energy_fn = energy_fn
        self.task_fn = task_fn
        self.alpha_energy = alpha_energy
        self.alpha_task = alpha_task
        self.lam = lam
        self.gamma = gamma
        self._prev_state: Optional[np.ndarray] = None

    def _potential(self, state: np.ndarray) -> float:
        phi_task = self.alpha_task * self.task_fn(state)
        phi_energy = -self.alpha_energy * self.energy_fn(state)
        return phi_task + phi_energy

    def _control_energy(self, action: np.ndarray) -> float:
        return 0.5 * float(np.dot(action, action))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_state = obs.copy()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        s = self._prev_state
        s_next = obs

        phi_s = self._potential(s)
        phi_s_next = self._potential(s_next)
        shaping = self.gamma * phi_s_next - phi_s
        penalty = self.lam * self._control_energy(action)

        shaped_reward = reward + shaping - penalty

        info["hears"] = {
            "original_reward": reward,
            "shaping": shaping,
            "control_penalty": penalty,
            "phi_s": phi_s,
            "phi_s_next": phi_s_next,
        }

        self._prev_state = obs.copy()
        return obs, shaped_reward, terminated, truncated, info
