from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ppo_driving.core.env import MultiAgentEnv
from ppo_driving.core.state import VehicleState
from ppo_driving.rl.ppo import ActorCritic, PPOConfig, RolloutBuffer


@dataclass
class RolloutMetrics:
    reward_mean: float
    reward_std: float
    done_rate: float


@dataclass
class PPOUpdateMetrics:
    policy_loss: float
    value_loss: float
    entropy: float
    total_loss: float


class PPOTrainer:
    def __init__(
        self,
        env: MultiAgentEnv,
        policy: ActorCritic,
        config: PPOConfig,
    ) -> None:
        self.env = env
        self.policy = policy
        self.config = config
        self.device = torch.device(config.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config.lr)
        self.buffer: RolloutBuffer | None = None
        limits = env.config.limits
        self._accel_scale = 0.5 * (limits.max_accel - limits.min_accel)
        self._accel_bias = 0.5 * (limits.max_accel + limits.min_accel)
        self._steer_scale = limits.max_steer

    def _scale_action(self, action: torch.Tensor) -> torch.Tensor:
        accel = action[..., 0] * self._accel_scale + self._accel_bias
        steer = action[..., 1] * self._steer_scale
        return torch.stack([accel, steer], dim=-1)

    def collect_rollouts(self, state: VehicleState) -> tuple[VehicleState, RolloutMetrics]:
        obs = self.env.observe(state)
        batch_size, num_vehicles, obs_dim = obs.shape
        num_envs = batch_size * num_vehicles
        action_dim = 2

        self.buffer = RolloutBuffer(
            rollout_steps=self.config.rollout_steps,
            num_envs=num_envs,
            obs_dim=obs_dim,
            action_dim=action_dim,
            device=self.device,
        )

        state = state
        for _ in range(self.config.rollout_steps):
            obs = self.env.observe(state)
            obs_flat = obs.view(num_envs, obs_dim)
            with torch.no_grad():
                dist, value = self.policy(obs_flat)
                action_flat = dist.sample()
                log_prob = dist.log_prob(action_flat)

            action = self._scale_action(action_flat).view(batch_size, num_vehicles, action_dim)
            step = self.env.step(state, action)

            reward_flat = step.reward.view(num_envs)
            done_flat = step.done.view(num_envs).float()

            self.buffer.add(
                obs=obs_flat.detach(),
                action=action_flat.detach(),
                log_prob=log_prob.detach(),
                value=value.detach(),
                reward=reward_flat.detach(),
                done=done_flat.detach(),
            )

            state = step.state
            if step.done.any():
                state = self.env.reset_done(state, step.done)

        with torch.no_grad():
            obs = self.env.observe(state)
            obs_flat = obs.view(num_envs, obs_dim)
            _, last_value = self.policy(obs_flat)

        self.buffer.compute_returns_advantages(
            last_value=last_value, gamma=self.config.gamma, gae_lambda=self.config.gae_lambda
        )
        reward_mean = float(self.buffer.rewards.mean().item())
        reward_std = float(self.buffer.rewards.std().item())
        done_rate = float(self.buffer.dones.mean().item())
        return state, RolloutMetrics(
            reward_mean=reward_mean,
            reward_std=reward_std,
            done_rate=done_rate,
        )

    def update(self) -> PPOUpdateMetrics:
        if self.buffer is None:
            raise RuntimeError("No rollouts collected.")

        advantages = self.buffer.advantages
        if self.config.normalize_adv:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            self.buffer.advantages = advantages

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        batches = self.buffer.get_batches(self.config.minibatch_size)
        num_batches = len(batches)

        for _ in range(self.config.update_epochs):
            for batch in batches:
                dist, value = self.policy(batch["obs"])
                log_prob = dist.log_prob(batch["actions"])
                entropy = dist.entropy().sum(dim=-1).mean()

                ratio = torch.exp(log_prob - batch["log_probs"])
                unclipped = ratio * batch["advantages"]
                clipped = torch.clamp(ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps)
                policy_loss = -torch.min(unclipped, clipped).mean()

                value_loss = nn.functional.mse_loss(value, batch["returns"])

                loss = (
                    policy_loss + self.config.vf_coef * value_loss - self.config.ent_coef * entropy
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()

        avg_policy_loss = total_policy_loss / (num_batches * self.config.update_epochs)
        avg_value_loss = total_value_loss / (num_batches * self.config.update_epochs)
        avg_entropy = total_entropy / (num_batches * self.config.update_epochs)
        total_loss = (
            avg_policy_loss
            + self.config.vf_coef * avg_value_loss
            - self.config.ent_coef * avg_entropy
        )
        return PPOUpdateMetrics(
            policy_loss=avg_policy_loss,
            value_loss=avg_value_loss,
            entropy=avg_entropy,
            total_loss=total_loss,
        )
