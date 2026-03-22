import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal
from torch.utils.tensorboard import SummaryWriter
from collections import deque

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class RolloutBuffer:
    def __init__(self, size, state_dim, action_dim):
        self.size = size
        self.states = np.zeros((size, state_dim), dtype=np.float32)
        self.actions = np.zeros((size, action_dim), dtype=np.float32)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.values = np.zeros(size, dtype=np.float32)
        self.log_probs = np.zeros(size, dtype=np.float32)
        self.dones = np.zeros(size, dtype=np.float32)
        self.returns = np.zeros(size, dtype=np.float32)
        self.advantages = np.zeros(size, dtype=np.float32)
        self.ptr = 0

    def add(self, state, action, reward, value, log_prob, done):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        self.dones[self.ptr] = done
        self.ptr += 1

    def compute_gae(self, last_value, gamma=0.99, lam=0.95):
        gae = 0.0
        for t in reversed(range(self.ptr)):
            next_val = last_value if t == self.ptr - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_val * (1 - self.dones[t]) - self.values[t]
            gae = delta + gamma * lam * (1 - self.dones[t]) * gae
            self.advantages[t] = gae
            self.returns[t] = gae + self.values[t]

    def get(self):
        n = self.ptr
        adv = self.advantages[:n]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        return (
            torch.FloatTensor(self.states[:n]).to(device),
            torch.FloatTensor(self.actions[:n]).to(device),
            torch.FloatTensor(self.returns[:n]).unsqueeze(1).to(device),
            torch.FloatTensor(self.log_probs[:n]).unsqueeze(1).to(device),
            torch.FloatTensor(adv).unsqueeze(1).to(device),
        )

    def is_full(self):
        return self.ptr >= self.size

    def reset(self):
        self.ptr = 0


class ActorCritic(nn.Module):
    LOG_STD_MIN, LOG_STD_MAX = -20, 2

    def __init__(self, state_dim, action_dim, hidden_dim=256, n_layers=2):
        super().__init__()
        layers = [nn.Linear(state_dim, hidden_dim), nn.Tanh()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        self.base = nn.Sequential(*layers)
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.value = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        x = self.base(state)
        return self.mean(x), self.log_std.expand_as(self.mean(x)), self.value(x)

    def get_dist(self, state):
        x = self.base(state)
        mean = self.mean(x)
        std = self.log_std.clamp(self.LOG_STD_MIN, self.LOG_STD_MAX).exp()
        return Normal(mean, std)

    def evaluate_actions(self, states, actions):
        dist = self.get_dist(states)
        log_probs = dist.log_prob(actions).sum(-1, keepdim=True)
        entropy = dist.entropy().sum(-1, keepdim=True)
        x = self.base(states)
        values = self.value(x)
        return log_probs, entropy, values


class PPO:
    """Proximal Policy Optimisation agent."""

    def __init__(
        self,
        env,
        hidden_dim: int = 256,
        n_layers: int = 2,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.0,
        value_coef: float = 0.5,
        n_epochs: int = 10,
        batch_size: int = 64,
        rollout_size: int = 2048,
        log_dir: str = "logs/ppo",
        save_dir: str = "models/ppo",
    ):
        self.env = env
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]

        self.ac = ActorCritic(state_dim, action_dim, hidden_dim, n_layers).to(device)
        self.opt = optim.Adam(self.ac.parameters(), lr=lr)
        self.buffer = RolloutBuffer(rollout_size, state_dim, action_dim)
        self.writer = SummaryWriter(log_dir)
        self.total_steps = 0

    @torch.no_grad()
    def select_action(self, state):
        s = torch.FloatTensor(state).unsqueeze(0).to(device)
        dist = self.ac.get_dist(s)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        value = self.ac.value(self.ac.base(s))
        return action.cpu().numpy()[0], log_prob.item(), value.item()

    def _update(self):
        states, actions, returns, old_log_probs, advantages = self.buffer.get()
        n = states.shape[0]
        for _ in range(self.n_epochs):
            idx = np.random.permutation(n)
            for start in range(0, n, self.batch_size):
                b = idx[start: start + self.batch_size]
                log_probs, entropy, values = self.ac.evaluate_actions(states[b], actions[b])
                ratio = torch.exp(log_probs - old_log_probs[b])
                surr1 = ratio * advantages[b]
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages[b]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(values, returns[b])
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy.mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), 0.5)
                self.opt.step()

    def learn(self, total_steps: int, seed: int = 12345, eval_freq: int = 10_000, eval_episodes: int = 10):
        np.random.seed(seed)
        torch.manual_seed(seed)
        state, _ = self.env.reset(seed=seed)
        ep_reward = 0.0
        reward_history = deque(maxlen=100)

        while self.total_steps < total_steps:
            action, log_prob, value = self.select_action(state)
            next_state, reward, te, tr, info = self.env.step(action)
            done = te or tr
            self.buffer.add(state, action, reward, value, log_prob, float(done))
            state = next_state
            ep_reward += info.get("hears", {}).get("original_reward", reward)
            self.total_steps += 1

            if done:
                reward_history.append(ep_reward)
                self.writer.add_scalar("train/episode_reward", ep_reward, self.total_steps)
                state, _ = self.env.reset()
                ep_reward = 0.0

            if self.buffer.is_full():
                with torch.no_grad():
                    s = torch.FloatTensor(state).unsqueeze(0).to(device)
                    last_val = self.ac.value(self.ac.base(s)).item()
                self.buffer.compute_gae(last_val, self.gamma, self.gae_lambda)
                self._update()
                self.buffer.reset()

            if self.total_steps % eval_freq == 0:
                mean_r = self.evaluate(eval_episodes)
                self.writer.add_scalar("eval/mean_reward", mean_r, self.total_steps)
                print(f"Steps {self.total_steps:>8d} | eval_reward {mean_r:.1f} | "
                      f"train_avg {np.mean(reward_history):.1f}")
        self.save()

    def evaluate(self, n_episodes: int = 10) -> float:
        rewards = []
        for _ in range(n_episodes):
            s, _ = self.env.reset()
            done, total = False, 0.0
            while not done:
                a, _, _ = self.select_action(s)
                s, r, te, tr, info = self.env.step(a)
                total += info.get("hears", {}).get("original_reward", r)
                done = te or tr
            rewards.append(total)
        return float(np.mean(rewards))

    def save(self):
        torch.save({"ac": self.ac.state_dict()}, os.path.join(self.save_dir, "ppo.pth"))

    def load(self, path: str):
        self.ac.load_state_dict(torch.load(path, map_location=device)["ac"])
