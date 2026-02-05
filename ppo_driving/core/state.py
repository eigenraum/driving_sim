from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass
class VehicleState:
    pos: torch.Tensor  # [B, N, 2]
    heading: torch.Tensor  # [B, N]
    speed: torch.Tensor  # [B, N]
    length: torch.Tensor  # [B, N]
    width: torch.Tensor  # [B, N]
    active: torch.Tensor  # [B, N] boolean mask
    s: torch.Tensor | None = None  # longitudinal coord for rewards/relations

    def clone(self) -> "VehicleState":
        return VehicleState(
            pos=self.pos.clone(),
            heading=self.heading.clone(),
            speed=self.speed.clone(),
            length=self.length.clone(),
            width=self.width.clone(),
            active=self.active.clone(),
            s=None if self.s is None else self.s.clone(),
        )


@dataclass
class Action:
    accel: torch.Tensor  # [B, N]
    steer: torch.Tensor  # [B, N]
