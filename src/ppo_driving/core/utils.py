from __future__ import annotations

import math

import torch


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angle to [-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    if tensor.device == device:
        return tensor
    return tensor.to(device)


def safe_norm(vec: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.sqrt((vec * vec).sum(dim=-1) + eps)


def unit_vector(vec: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    norm = safe_norm(vec, eps=eps)
    return vec / norm.unsqueeze(-1)
