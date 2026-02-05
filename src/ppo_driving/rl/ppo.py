from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Normal


@dataclass
class PPOConfig:
    rollout_steps: int = 128
    update_epochs: int = 4
    minibatch_size: int = 1024
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    normalize_adv: bool = True
    device: str = "cpu"


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: tuple[int, int] = (128, 128),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last_dim = obs_dim
        for hidden in hidden_sizes:
            layers.append(nn.Linear(last_dim, hidden))
            layers.append(nn.Tanh())
            last_dim = hidden
        self.backbone = nn.Sequential(*layers)
        self.policy_mean = nn.Linear(last_dim, action_dim)
        self.value_head = nn.Linear(last_dim, 1)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, obs: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        features = self.backbone(obs)
        mean = self.policy_mean(features)
        std = torch.exp(self.log_std).expand_as(mean)
        dist = Normal(mean, std)
        value = self.value_head(features).squeeze(-1)
        return dist, value


class RolloutBuffer:
    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        obs_dim: int,
        action_dim: int,
        device: torch.device,
    ) -> None:
        self.rollout_steps = rollout_steps
        self.num_envs = num_envs
        self.obs = torch.zeros((rollout_steps, num_envs, obs_dim), device=device)
        self.actions = torch.zeros((rollout_steps, num_envs, action_dim), device=device)
        self.log_probs = torch.zeros((rollout_steps, num_envs), device=device)
        self.values = torch.zeros((rollout_steps, num_envs), device=device)
        self.rewards = torch.zeros((rollout_steps, num_envs), device=device)
        self.dones = torch.zeros((rollout_steps, num_envs), device=device)
        self.advantages = torch.zeros((rollout_steps, num_envs), device=device)
        self.returns = torch.zeros((rollout_steps, num_envs), device=device)
        self.step = 0

    def add(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        log_prob: torch.Tensor,
        value: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
    ) -> None:
        self.obs[self.step] = obs
        self.actions[self.step] = action
        self.log_probs[self.step] = log_prob
        self.values[self.step] = value
        self.rewards[self.step] = reward
        self.dones[self.step] = done
        self.step += 1

    def compute_returns_advantages(
        self, last_value: torch.Tensor, gamma: float, gae_lambda: float
    ) -> None:
        last_adv = torch.zeros_like(last_value)
        next_value = last_value
        for t in reversed(range(self.rollout_steps)):
            mask = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_value * mask - self.values[t]
            last_adv = delta + gamma * gae_lambda * mask * last_adv
            self.advantages[t] = last_adv
            next_value = self.values[t]
        self.returns = self.advantages + self.values

    def get_batches(self, minibatch_size: int) -> list[dict[str, torch.Tensor]]:
        batch_size = self.rollout_steps * self.num_envs
        indices = torch.randperm(batch_size, device=self.obs.device)
        obs = self.obs.reshape(batch_size, -1)
        actions = self.actions.reshape(batch_size, -1)
        log_probs = self.log_probs.reshape(batch_size)
        advantages = self.advantages.reshape(batch_size)
        returns = self.returns.reshape(batch_size)
        values = self.values.reshape(batch_size)

        batches = []
        for start in range(0, batch_size, minibatch_size):
            idx = indices[start : start + minibatch_size]
            batches.append(
                {
                    "obs": obs[idx],
                    "actions": actions[idx],
                    "log_probs": log_probs[idx],
                    "advantages": advantages[idx],
                    "returns": returns[idx],
                    "values": values[idx],
                }
            )
        return batches
