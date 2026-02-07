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
    pref_time_gap: torch.Tensor | None = None
    pref_distance: torch.Tensor | None = None
    pref_acc_weight: torch.Tensor | None = None

    def clone(self) -> VehicleState:
        return VehicleState(
            pos=self.pos.clone(),
            heading=self.heading.clone(),
            speed=self.speed.clone(),
            length=self.length.clone(),
            width=self.width.clone(),
            active=self.active.clone(),
            s=None if self.s is None else self.s.clone(),
            pref_time_gap=None if self.pref_time_gap is None else self.pref_time_gap.clone(),
            pref_distance=None if self.pref_distance is None else self.pref_distance.clone(),
            pref_acc_weight=None if self.pref_acc_weight is None else self.pref_acc_weight.clone(),
        )


@dataclass
class Action:
    accel: torch.Tensor  # [B, N]
    steer: torch.Tensor  # [B, N]
