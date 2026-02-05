from __future__ import annotations

import torch

from .maps import BaseMap
from .state import Action, VehicleState
from .utils import wrap_angle


class BasePolicy:
    def act(self, obs: torch.Tensor, state: VehicleState) -> Action:
        raise NotImplementedError


class ConstantSpeedPolicy(BasePolicy):
    def __init__(
        self,
        road_map: BaseMap,
        target_speed: float = 8.0,
        speed_gain: float = 1.0,
        steer_gain: float = 2.0,
    ) -> None:
        self.road_map = road_map
        self.target_speed = target_speed
        self.speed_gain = speed_gain
        self.steer_gain = steer_gain

    def act(self, obs: torch.Tensor, state: VehicleState) -> Action:
        # Simple proportional controller towards target speed and lane heading
        lane_heading = self.road_map.lane_heading(state.pos)
        heading_error = wrap_angle(lane_heading - state.heading)

        accel = self.speed_gain * (self.target_speed - state.speed)
        steer = self.steer_gain * heading_error

        # Zero out inactive vehicles
        accel = torch.where(state.active, accel, torch.zeros_like(accel))
        steer = torch.where(state.active, steer, torch.zeros_like(steer))

        return Action(accel=accel, steer=steer)
