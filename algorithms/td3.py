import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from collections import deque
from algorithms.sac import ReplayBuffer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256, n_layers=2, action_space=None):
        super().__init__()
        layers = [nn.Linear(state_dim, hidden_dim), nn.ReLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        layers.append(nn.Linear(hidden_dim, action_dim))
        self.net = nn.Sequential(*layers)
        if action_space is not None:
            self.scale = torch.FloatTensor((action_space.high - action_space.low) / 2.0).to(device)
            self.bias = torch.FloatTensor((action_space.high + action_space.low) / 2.0).to(device)
        else:
            self.scale = torch.tensor(1.0).to(device)
            self.bias = torch.tensor(0.0).to(device)

    def forward(self, state):
        return torch.tanh(self.net(state)) * self.scale + self.bias


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256, n_layers=2):
        super().__init__()
        def _mlp():
            layers = [nn.Linear(state_dim + action_dim, hidden_dim), nn.ReLU()]
            for _ in range(n_layers - 1):
                layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
            layers.append(nn.Linear(hidden_dim, 1))
            return nn.Sequential(*layers)
        self.q1 = _mlp()
        self.q2 = _mlp()

    def forward(self, state, action):
        sa = torch.cat([state, action], 1)
        return self.q1(sa), self.q2(sa)


class TD3:
    """Twin Delayed Deep Deterministic Policy Gradient agent."""

    def __init__(
        self,
        env,
        hidden_dim: int = 256,
        n_layers: int = 2,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        policy_delay: int = 2,
        exploration_noise: float = 0.1,
        batch_size: int = 256,
        buffer_size: int = 1_000_000,
        learning_starts: int = 10_000,
        log_dir: str = "logs/td3",
        save_dir: str = "models/td3",
    ):
        self.env = env
        self.gamma = gamma
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_delay = policy_delay
        self.exploration_noise = exploration_noise
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        self.action_scale = (env.action_space.high - env.action_space.low) / 2.0
        self.action_bias = (env.action_space.high + env.action_space.low) / 2.0

        self.actor = Actor(state_dim, action_dim, hidden_dim, n_layers, env.action_space).to(device)
        self.actor_target = Actor(state_dim, action_dim, hidden_dim, n_layers, env.action_space).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic = Critic(state_dim, action_dim, hidden_dim, n_layers).to(device)
        self.critic_target = Critic(state_dim, action_dim, hidden_dim, n_layers).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=lr)

        self.buffer = ReplayBuffer(buffer_size, state_dim, action_dim)
        self.writer = SummaryWriter(log_dir)
        self.total_steps = 0
        self._updates = 0

    @torch.no_grad()
    def select_action(self, state, evaluate=False):
        s = torch.FloatTensor(state).unsqueeze(0).to(device)
        action = self.actor(s).cpu().numpy()[0]
        if not evaluate:
            noise = np.random.normal(0, self.exploration_noise * self.action_scale, size=action.shape)
            action = np.clip(action + noise, self.env.action_space.low, self.env.action_space.high)
        return action

    def _update(self):
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        self._updates += 1

        with torch.no_grad():
            noise = torch.clamp(
                torch.randn_like(actions) * self.policy_noise, -self.noise_clip, self.noise_clip
            )
            na = torch.clamp(self.actor_target(next_states) + noise,
                             torch.FloatTensor(self.env.action_space.low).to(device),
                             torch.FloatTensor(self.env.action_space.high).to(device))
            nq1, nq2 = self.critic_target(next_states, na)
            target_q = rewards + (1 - dones) * self.gamma * torch.min(nq1, nq2)

        q1, q2 = self.critic(states, actions)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        actor_loss = torch.tensor(0.0)
        if self._updates % self.policy_delay == 0:
            actor_loss = -self.critic.q1(torch.cat([states, self.actor(states)], 1)).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()
            for tp, p in zip(self.actor_target.parameters(), self.actor.parameters()):
                tp.data.copy_(tp.data * (1 - self.tau) + p.data * self.tau)
            for tp, p in zip(self.critic_target.parameters(), self.critic.parameters()):
                tp.data.copy_(tp.data * (1 - self.tau) + p.data * self.tau)

        return critic_loss.item(), actor_loss.item()

    def learn(self, total_steps: int, seed: int = 12345, eval_freq: int = 5000, eval_episodes: int = 10):
        np.random.seed(seed)
        torch.manual_seed(seed)
        state, _ = self.env.reset(seed=seed)
        ep_reward = 0.0
        reward_history = deque(maxlen=100)

        while self.total_steps < total_steps:
            if self.total_steps < self.learning_starts:
                action = self.env.action_space.sample()
            else:
                action = self.select_action(state)

            next_state, reward, te, tr, info = self.env.step(action)
            done = te or tr
            self.buffer.add(state, action, reward, next_state, float(done))
            state = next_state
            ep_reward += info.get("hears", {}).get("original_reward", reward)
            self.total_steps += 1

            if done:
                reward_history.append(ep_reward)
                self.writer.add_scalar("train/episode_reward", ep_reward, self.total_steps)
                state, _ = self.env.reset()
                ep_reward = 0.0

            if self.total_steps >= self.learning_starts:
                cl, al = self._update()
                self.writer.add_scalar("train/critic_loss", cl, self.total_steps)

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
                a = self.select_action(s, evaluate=True)
                s, r, te, tr, info = self.env.step(a)
                total += info.get("hears", {}).get("original_reward", r)
                done = te or tr
            rewards.append(total)
        return float(np.mean(rewards))

    def save(self):
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict()},
                   os.path.join(self.save_dir, "td3.pth"))

    def load(self, path: str):
        ckpt = torch.load(path, map_location=device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
