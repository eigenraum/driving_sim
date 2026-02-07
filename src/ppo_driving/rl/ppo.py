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
    sigma_min: float = 1e-2
    device: str = "cpu"


def _atanh(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (torch.log1p(x) - torch.log1p(-x))


class SquashedNormal:
    def __init__(self, mean: torch.Tensor, std: torch.Tensor, eps: float = 1e-6) -> None:
        self.base_dist = Normal(mean, std)
        self.eps = eps

    def sample(self) -> torch.Tensor:
        z = self.base_dist.sample()
        return torch.tanh(z)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        clipped = torch.clamp(value, -1 + self.eps, 1 - self.eps)
        pre_tanh = _atanh(clipped)
        log_prob = self.base_dist.log_prob(pre_tanh) - torch.log(1 - clipped**2 + self.eps)
        return log_prob.sum(dim=-1)

    def entropy(self) -> torch.Tensor:
        return self.base_dist.entropy()

    @property
    def mean(self) -> torch.Tensor:
        return torch.tanh(self.base_dist.mean)


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: tuple[int, int] = (50, 50),
        sigma_min: float = 1e-2,
    ) -> None:
        super().__init__()
        self.sigma_min = sigma_min

        self.policy_net = self._build_mlp(obs_dim, hidden_sizes, action_dim)
        self.value_net = self._build_mlp(obs_dim, hidden_sizes, 1)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def _build_mlp(
        self, input_dim: int, hidden_sizes: tuple[int, int], output_dim: int
    ) -> nn.Sequential:
        layers: list[nn.Module] = []
        last_dim = input_dim
        for hidden in hidden_sizes:
            layers.append(nn.Linear(last_dim, hidden))
            layers.append(nn.Tanh())
            last_dim = hidden
        layers.append(nn.Linear(last_dim, output_dim))
        return nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> tuple[SquashedNormal, torch.Tensor]:
        mean = self.policy_net(obs)
        std = torch.exp(self.log_std).clamp(min=self.sigma_min)
        std = std.expand_as(mean)
        dist = SquashedNormal(mean, std)
        value = self.value_net(obs).squeeze(-1)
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
