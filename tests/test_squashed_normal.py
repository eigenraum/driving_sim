from __future__ import annotations

import torch
from ppo_driving.rl.ppo import SquashedNormal


def test_squashed_normal_log_prob_finite() -> None:
    mean = torch.zeros((2, 2))
    std = torch.ones((2, 2))
    dist = SquashedNormal(mean, std)
    actions = torch.tensor([[0.0, 0.5], [0.99, -0.99]])
    log_prob = dist.log_prob(actions)
    assert torch.isfinite(log_prob).all()


def test_squashed_normal_mean_bounds() -> None:
    mean = torch.tensor([[5.0, -5.0]])
    std = torch.ones_like(mean)
    dist = SquashedNormal(mean, std)
    assert torch.all(dist.mean <= 1.0)
    assert torch.all(dist.mean >= -1.0)
