"""H-EARS SAC controller for TruckSim vehicle experiments.

TruckSim co-simulation interface
---------------------------------
TruckSim communicates over its Python API (trucksim_api).  The API is a
commercial product and is NOT included in this repository.  To use this
controller you must have a licensed TruckSim installation and the
corresponding Python bindings available in your Python path.

Interface contract
------------------
The environment object passed to H_EARS_RL_Controller must expose:
    env.reset()          -> (obs: np.ndarray[17], info: dict)
    env.step(action)     -> (obs, reward, terminated, truncated, info)
    env.action_space     -> gymnasium.spaces.Box (low, high, shape=(3,))
    env.observation_space -> gymnasium.spaces.Box  shape=(17,)

State layout (17-dim, all values normalised unless noted)
---------------------------------------------------------
    [0]  vx / v_max                  longitudinal speed
    [1]  vy / v_max                  lateral speed
    [2]  yaw_rate / yaw_rate_max     normalised yaw rate
    [3]  sideslip / pi               normalised sideslip angle
    [4]  ax / g                      longitudinal acceleration
    [5]  ay / g                      lateral acceleration
    [6-9]  wheel speeds (4 wheels)   normalised
    [10-12] slip ratios / tyre terms
    [13] enhanced yaw rate
    [14] X position / 50 m
    [15] sin(yaw)
    [16] cos(yaw)

Action layout (3-dim, physical units)
--------------------------------------
    [0]  yaw_rate_ref  (rad/s)
    [1]  sideslip_ref  (rad)
    [2]  vx_ref        (m/s)
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from torch.utils.tensorboard import SummaryWriter
from collections import deque

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

STATE_DIM  = 17
ACTION_DIM = 3
MAX_YAW_RATE  = np.radians(8.0)
MAX_SIDESLIP  = np.radians(2.0)
MAX_SPEED     = 20.0


class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.ptr = self.size = 0
        self.states      = np.zeros((capacity, STATE_DIM),  dtype=np.float32)
        self.actions     = np.zeros((capacity, ACTION_DIM), dtype=np.float32)
        self.rewards     = np.zeros((capacity, 1),          dtype=np.float32)
        self.next_states = np.zeros((capacity, STATE_DIM),  dtype=np.float32)
        self.dones       = np.zeros((capacity, 1),          dtype=np.float32)

    def add(self, s, a, r, ns, d):
        self.states[self.ptr] = s
        self.actions[self.ptr] = a
        self.rewards[self.ptr] = r
        self.next_states[self.ptr] = ns
        self.dones[self.ptr] = d
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (torch.FloatTensor(self.states[idx]).to(device),
                torch.FloatTensor(self.actions[idx]).to(device),
                torch.FloatTensor(self.rewards[idx]).to(device),
                torch.FloatTensor(self.next_states[idx]).to(device),
                torch.FloatTensor(self.dones[idx]).to(device))


class StateNormalizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(STATE_DIM))
        self.register_buffer("std",  torch.ones(STATE_DIM))
        self._n = 0

    def forward(self, x):
        return torch.clamp((x - self.mean) / (self.std + 1e-8), -10.0, 10.0)

    def update(self, batch: torch.Tensor):
        if torch.isnan(batch).any():
            return
        self.mean = 0.995 * self.mean + 0.005 * batch.mean(0)
        self.std  = torch.sqrt(0.995 * self.std ** 2 + 0.005 * batch.var(0) + 1e-8)
        self.std  = torch.clamp(self.std, 0.1)


class Actor(nn.Module):
    LOG_STD_MIN, LOG_STD_MAX = -20, 2

    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_DIM, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),    nn.ReLU(),
        )
        self.mean_head    = nn.Linear(hidden, ACTION_DIM)
        self.log_std_head = nn.Linear(hidden, ACTION_DIM)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        h = self.net(x)
        mean = self.mean_head(h)
        log_std = torch.tanh(self.log_std_head(h))
        log_std = self.LOG_STD_MIN + 0.5 * (self.LOG_STD_MAX - self.LOG_STD_MIN) * (log_std + 1)
        return mean, log_std

    def sample(self, x):
        mean, log_std = self.forward(x)
        std = log_std.exp()
        x_t = Normal(mean, std).rsample()
        action = torch.tanh(x_t)
        log_prob = Normal(mean, std).log_prob(x_t) - torch.log(1 - action.pow(2) + 1e-6)
        return action, log_prob.sum(1, keepdim=True), mean

    def deterministic(self, x):
        with torch.no_grad():
            mean, _ = self.forward(x)
            return torch.tanh(mean)


class Critic(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        def _q():
            return nn.Sequential(
                nn.Linear(STATE_DIM + ACTION_DIM, hidden), nn.ReLU(),
                nn.Linear(hidden, hidden), nn.ReLU(),
                nn.Linear(hidden, 1),
            )
        self.q1 = _q()
        self.q2 = _q()
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, s, a):
        sa = torch.cat([s, a], 1)
        return self.q1(sa), self.q2(sa)


class H_EARS_RL_Controller:
    """H-EARS SAC controller for vehicle domain.

    Usage::

        from vehicle.rl_controller import H_EARS_RL_Controller
        from your_trucksim_env import TruckSimEnv   # your TruckSim wrapper

        env = TruckSimEnv(...)
        agent = H_EARS_RL_Controller()
        agent.train(env, episodes=500)
    """

    def __init__(
        self,
        gamma: float = 0.99,
        tau: float = 0.005,
        lr_actor: float = 1e-4,
        lr_critic: float = 3e-5,
        batch_size: int = 256,
        buffer_size: int = 1_000_000,
        learning_starts: int = 2_000,
        gradient_steps: int = 3,
        log_dir: str = "logs/vehicle",
        save_dir: str = "models/vehicle",
        model_path: str = None,
    ):
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.gradient_steps = gradient_steps
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        self.normalizer    = StateNormalizer().to(device)
        self.actor         = Actor().to(device)
        self.critic        = Critic().to(device)
        self.critic_target = Critic().to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt  = optim.Adam(self.actor.parameters(),  lr=lr_actor)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=lr_critic)

        self.log_alpha   = torch.zeros(1, requires_grad=True, device=device)
        self.alpha       = self.log_alpha.exp()
        self.alpha_opt   = optim.Adam([self.log_alpha], lr=lr_actor)
        self.target_ent  = -float(ACTION_DIM)

        self.buffer = ReplayBuffer(buffer_size)
        self.writer = SummaryWriter(log_dir)
        self.total_steps = 0

        if model_path:
            self.load(model_path)

    def _to_physical(self, action_norm: np.ndarray) -> np.ndarray:
        wz   = float(action_norm[0]) * MAX_YAW_RATE
        beta = float(action_norm[1]) * MAX_SIDESLIP
        vx   = (float(action_norm[2]) + 1.0) * 0.5 * MAX_SPEED
        return np.array([wz, beta, vx])

    def _to_norm(self, action_phys: np.ndarray) -> np.ndarray:
        return np.array([
            action_phys[0] / MAX_YAW_RATE,
            action_phys[1] / MAX_SIDESLIP,
            action_phys[2] / MAX_SPEED * 2.0 - 1.0,
        ])

    @torch.no_grad()
    def act(self, state: np.ndarray, evaluate: bool = False) -> np.ndarray:
        s = torch.FloatTensor(state).unsqueeze(0).to(device)
        ns = self.normalizer(s)
        if evaluate:
            a_norm = self.actor.deterministic(ns).cpu().numpy()[0]
        else:
            a_norm, _, _ = self.actor.sample(ns)
            a_norm = a_norm.cpu().numpy()[0]
        return self._to_physical(a_norm)

    def _update(self):
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        if self.total_steps % 50 == 0:
            self.normalizer.update(states)

        ns = self.normalizer(states)
        nns = self.normalizer(next_states)

        with torch.no_grad():
            na, nlp, _ = self.actor.sample(nns)
            nq1, nq2   = self.critic_target(nns, na)
            target_q   = rewards + self.gamma * (1 - dones) * (torch.min(nq1, nq2) - self.alpha * nlp)

        q1, q2 = self.critic(ns, actions)
        import torch.nn.functional as F
        c_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad()
        c_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.critic_opt.step()

        for p in self.critic.parameters():
            p.requires_grad_(False)
        new_a, lp, _ = self.actor.sample(ns)
        a_loss = (self.alpha.detach() * lp - torch.min(*self.critic(ns, new_a))).mean()
        self.actor_opt.zero_grad()
        a_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.actor_opt.step()
        for p in self.critic.parameters():
            p.requires_grad_(True)

        al_loss = -(self.log_alpha * (lp + self.target_ent).detach()).mean()
        self.alpha_opt.zero_grad()
        al_loss.backward()
        self.alpha_opt.step()
        self.alpha = torch.clamp(self.log_alpha.exp(), 0.05, 2.5)

        for tp, p in zip(self.critic_target.parameters(), self.critic.parameters()):
            tp.data.copy_(tp.data * (1 - self.tau) + p.data * self.tau)

    def train(self, env, episodes: int = 500, seed: int = 12345):
        np.random.seed(seed)
        torch.manual_seed(seed)
        reward_history = deque(maxlen=100)

        for ep in range(episodes):
            state, _ = env.reset(seed=seed + ep)
            done, ep_reward, ep_steps = False, 0.0, 0

            while not done and ep_steps < 20_000:
                if self.total_steps < self.learning_starts:
                    action_phys = np.array([0.0, 0.0, np.random.uniform(5.0, 15.0)])
                else:
                    action_phys = self.act(state)

                next_state, reward, te, tr, info = env.step(action_phys)
                done = te or tr

                shaped = info.get("hears", {}).get("shaped_reward", reward)
                self.buffer.add(state, self._to_norm(action_phys), shaped, next_state, float(done))
                self.writer.add_scalar("rewards/raw", reward, self.total_steps)
                self.writer.add_scalar("rewards/shaped", shaped, self.total_steps)

                state = next_state
                ep_reward += reward
                ep_steps += 1
                self.total_steps += 1

                if self.total_steps >= self.learning_starts:
                    for _ in range(self.gradient_steps):
                        self._update()

            reward_history.append(ep_reward)
            self.writer.add_scalar("episode/reward", ep_reward, ep)
            if ep % 10 == 0:
                print(f"Episode {ep:4d} | steps {self.total_steps:>8d} | "
                      f"reward {ep_reward:7.1f} | avg100 {np.mean(reward_history):7.1f}")
            if ep % 50 == 0 and ep > 0:
                self.save()

        self.save()

    def save(self, tag: str = ""):
        fname = f"hears_vehicle{tag}.pth"
        torch.save({
            "actor":          self.actor.state_dict(),
            "critic":         self.critic.state_dict(),
            "critic_target":  self.critic_target.state_dict(),
            "normalizer":     self.normalizer.state_dict(),
            "alpha":          self.alpha.item(),
            "total_steps":    self.total_steps,
        }, os.path.join(self.save_dir, fname))

    def load(self, path: str):
        ckpt = torch.load(path, map_location=device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self.normalizer.load_state_dict(ckpt["normalizer"])
        self.total_steps = ckpt.get("total_steps", 0)
