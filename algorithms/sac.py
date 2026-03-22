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


class ReplayBuffer:
    def __init__(self, capacity, state_dim, action_dim):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

    def add(self, state, action, reward, next_state, done):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.FloatTensor(self.states[idx]).to(device),
            torch.FloatTensor(self.actions[idx]).to(device),
            torch.FloatTensor(self.rewards[idx]).to(device),
            torch.FloatTensor(self.next_states[idx]).to(device),
            torch.FloatTensor(self.dones[idx]).to(device),
        )


class Actor(nn.Module):
    LOG_STD_MIN = -20
    LOG_STD_MAX = 2

    def __init__(self, state_dim, action_dim, hidden_dim=256, n_layers=2, action_space=None):
        super().__init__()
        layers = [nn.Linear(state_dim, hidden_dim), nn.ReLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        self.net = nn.Sequential(*layers)
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)
        if action_space is not None:
            self.action_scale = torch.FloatTensor((action_space.high - action_space.low) / 2.0).to(device)
            self.action_bias = torch.FloatTensor((action_space.high + action_space.low) / 2.0).to(device)
        else:
            self.action_scale = torch.tensor(1.0).to(device)
            self.action_bias = torch.tensor(0.0).to(device)

    def forward(self, state):
        x = self.net(state)
        mean = self.mean(x)
        log_std = torch.clamp(self.log_std(x), self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mean, log_std

    def sample(self, state):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        x_t = Normal(mean, std).rsample()
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = Normal(mean, std).log_prob(x_t)
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        mean_action = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean_action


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


class SAC:
    """Soft Actor-Critic agent.

    Compatible with any Gymnasium environment wrapped by HEARSWrapper.
    """

    def __init__(
        self,
        env,
        hidden_dim: int = 256,
        n_layers: int = 2,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        batch_size: int = 256,
        buffer_size: int = 1_000_000,
        learning_starts: int = 10_000,
        train_freq: int = 1,
        gradient_steps: int = 1,
        log_dir: str = "logs/sac",
        save_dir: str = "models/sac",
    ):
        self.env = env
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.train_freq = train_freq
        self.gradient_steps = gradient_steps
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]

        self.actor = Actor(state_dim, action_dim, hidden_dim, n_layers, env.action_space).to(device)
        self.critic = Critic(state_dim, action_dim, hidden_dim, n_layers).to(device)
        self.critic_target = Critic(state_dim, action_dim, hidden_dim, n_layers).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=lr)

        self.target_entropy = -float(np.prod(env.action_space.shape))
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha = self.log_alpha.exp()
        self.alpha_opt = optim.Adam([self.log_alpha], lr=lr)

        self.buffer = ReplayBuffer(buffer_size, state_dim, action_dim)
        self.writer = SummaryWriter(log_dir)
        self.total_steps = 0

    @torch.no_grad()
    def select_action(self, state, evaluate=False):
        s = torch.FloatTensor(state).unsqueeze(0).to(device)
        if evaluate:
            _, _, action = self.actor.sample(s)
        else:
            action, _, _ = self.actor.sample(s)
        return action.cpu().numpy()[0]

    def _update(self):
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        with torch.no_grad():
            na, nlog, _ = self.actor.sample(next_states)
            nq1, nq2 = self.critic_target(next_states, na)
            nq = torch.min(nq1, nq2) - self.alpha * nlog
            target_q = rewards + (1 - dones) * self.gamma * nq

        cq1, cq2 = self.critic(states, actions)
        critic_loss = F.mse_loss(cq1, target_q) + F.mse_loss(cq2, target_q)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        new_a, log_pi, _ = self.actor.sample(states)
        q1, q2 = self.critic(states, new_a)
        actor_loss = (self.alpha * log_pi - torch.min(q1, q2)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()
        self.alpha = self.log_alpha.exp()

        for tp, p in zip(self.critic_target.parameters(), self.critic.parameters()):
            tp.data.copy_(tp.data * (1 - self.tau) + p.data * self.tau)

        return critic_loss.item(), actor_loss.item()

    def learn(self, total_steps: int, seed: int = 12345, eval_freq: int = 5000, eval_episodes: int = 10):
        np.random.seed(seed)
        torch.manual_seed(seed)

        state, _ = self.env.reset(seed=seed)
        ep_reward, ep_steps = 0.0, 0
        reward_history = deque(maxlen=100)

        while self.total_steps < total_steps:
            if self.total_steps < self.learning_starts:
                action = self.env.action_space.sample()
            else:
                action = self.select_action(state)

            next_state, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            self.buffer.add(state, action, reward, next_state, float(done))

            state = next_state
            ep_reward += info.get("hears", {}).get("original_reward", reward)
            ep_steps += 1
            self.total_steps += 1

            if done:
                reward_history.append(ep_reward)
                self.writer.add_scalar("train/episode_reward", ep_reward, self.total_steps)
                state, _ = self.env.reset()
                ep_reward, ep_steps = 0.0, 0

            if self.total_steps >= self.learning_starts and self.total_steps % self.train_freq == 0:
                for _ in range(self.gradient_steps):
                    cl, al = self._update()
                self.writer.add_scalar("train/critic_loss", cl, self.total_steps)
                self.writer.add_scalar("train/actor_loss", al, self.total_steps)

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
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
        }, os.path.join(self.save_dir, "sac.pth"))

    def load(self, path: str):
        ckpt = torch.load(path, map_location=device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
