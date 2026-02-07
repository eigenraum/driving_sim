from __future__ import annotations

import torch

from .config import VehicleGeometry, VehicleLimits
from .state import Action, VehicleState
from .utils import wrap_angle


class KinematicBicycleModel:
    def __init__(self, geometry: VehicleGeometry, limits: VehicleLimits) -> None:
        self.geometry = geometry
        self.limits = limits

    def step(self, state: VehicleState, action: Action, dt: float) -> VehicleState:
        accel = torch.clamp(action.accel, self.limits.min_accel, self.limits.max_accel)
        steer = torch.clamp(action.steer, -self.limits.max_steer, self.limits.max_steer)

        lr = self.geometry.lr
        lf = self.geometry.lf
        beta = torch.atan((lr / (lf + lr)) * torch.tan(steer))

        heading = state.heading
        speed = state.speed

        dx = speed * torch.cos(heading + beta)
        dy = speed * torch.sin(heading + beta)
        heading_dot = speed * torch.sin(beta) / lr

        new_pos = state.pos + torch.stack([dx, dy], dim=-1) * dt
        new_heading = wrap_angle(heading + heading_dot * dt)
        new_speed = speed + accel * dt
        new_speed = torch.clamp(new_speed, self.limits.min_speed, self.limits.max_speed)

        return VehicleState(
            pos=new_pos,
            heading=new_heading,
            speed=new_speed,
            length=state.length,
            width=state.width,
            active=state.active,
            s=None,
            pref_time_gap=state.pref_time_gap,
            pref_distance=state.pref_distance,
            pref_acc_weight=state.pref_acc_weight,
        )
