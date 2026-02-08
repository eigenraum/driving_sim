from __future__ import annotations

import torch

from .config import VehicleLimits
from .maps import BaseMap, RoundaboutMap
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


class BrakePolicy(BasePolicy):
    def __init__(self, brake_accel: float = -3.0) -> None:
        self.brake_accel = -abs(float(brake_accel))

    def act(self, obs: torch.Tensor, state: VehicleState) -> Action:
        accel = torch.full_like(state.speed, self.brake_accel)
        steer = torch.zeros_like(state.speed)

        accel = torch.where(state.active, accel, torch.zeros_like(accel))
        steer = torch.where(state.active, steer, torch.zeros_like(steer))
        return Action(accel=accel, steer=steer)


class CoastPolicy(BasePolicy):
    def act(self, obs: torch.Tensor, state: VehicleState) -> Action:
        accel = torch.zeros_like(state.speed)
        steer = torch.zeros_like(state.speed)
        accel = torch.where(state.active, accel, torch.zeros_like(accel))
        steer = torch.where(state.active, steer, torch.zeros_like(steer))
        return Action(accel=accel, steer=steer)


class RandomPolicy(BasePolicy):
    def __init__(
        self,
        limits: VehicleLimits,
        generator: torch.Generator | None = None,
    ) -> None:
        self.limits = limits
        self.generator = generator

    def act(self, obs: torch.Tensor, state: VehicleState) -> Action:
        device = state.pos.device
        accel = torch.rand(state.speed.shape, device=device, generator=self.generator)
        accel = accel * (self.limits.max_accel - self.limits.min_accel) + self.limits.min_accel
        steer = torch.rand(state.speed.shape, device=device, generator=self.generator)
        steer = steer * (2.0 * self.limits.max_steer) - self.limits.max_steer

        accel = torch.where(state.active, accel, torch.zeros_like(accel))
        steer = torch.where(state.active, steer, torch.zeros_like(steer))
        return Action(accel=accel, steer=steer)


class EpsilonRandomPolicyWrapper(BasePolicy):
    def __init__(
        self,
        base: BasePolicy,
        limits: VehicleLimits,
        epsilon: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> None:
        self.base = base
        self.epsilon = float(epsilon)
        self.generator = generator
        self.random_policy = RandomPolicy(limits, generator=generator)

    def act(self, obs: torch.Tensor, state: VehicleState) -> Action:
        if self.epsilon <= 0.0:
            return self.base.act(obs, state)
        if self.epsilon >= 1.0:
            return self.random_policy.act(obs, state)

        base_action = self.base.act(obs, state)
        random_action = self.random_policy.act(obs, state)
        mask = (
            torch.rand(state.speed.shape, device=state.speed.device, generator=self.generator)
            < self.epsilon
        )
        accel = torch.where(mask, random_action.accel, base_action.accel)
        steer = torch.where(mask, random_action.steer, base_action.steer)
        return Action(accel=accel, steer=steer)


class NoisyPolicyWrapper(BasePolicy):
    def __init__(
        self,
        base: BasePolicy,
        accel_std: float = 0.0,
        steer_std: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> None:
        self.base = base
        self.accel_std = float(accel_std)
        self.steer_std = float(steer_std)
        self.generator = generator

    def act(self, obs: torch.Tensor, state: VehicleState) -> Action:
        action = self.base.act(obs, state)
        if self.accel_std > 0:
            noise = torch.randn(
                action.accel.shape, device=action.accel.device, generator=self.generator
            )
            action = Action(accel=action.accel + noise * self.accel_std, steer=action.steer)
        if self.steer_std > 0:
            noise = torch.randn(
                action.steer.shape, device=action.steer.device, generator=self.generator
            )
            action = Action(accel=action.accel, steer=action.steer + noise * self.steer_std)
        return action


class RoundaboutYieldPolicy(BasePolicy):
    def __init__(
        self,
        road_map: BaseMap,
        target_speed: float = 8.0,
        speed_gain: float = 1.0,
        steer_gain: float = 2.0,
        yield_time: float = 1.5,
        yield_distance: float = 8.0,
    ) -> None:
        self.road_map = road_map
        self.target_speed = target_speed
        self.speed_gain = speed_gain
        self.steer_gain = steer_gain
        self.yield_time = yield_time
        self.yield_distance = yield_distance

    def should_yield(self, state: VehicleState) -> torch.Tensor:
        if not isinstance(self.road_map, RoundaboutMap):
            return torch.zeros_like(state.active)
        d_ccv, t_ccv, entry = self.road_map.closest_conflicting(state)
        return entry & ((t_ccv < self.yield_time) | (d_ccv < self.yield_distance))

    def act(self, obs: torch.Tensor, state: VehicleState) -> Action:
        lane_heading = self.road_map.lane_heading(state.pos)
        heading_error = wrap_angle(lane_heading - state.heading)

        desired_speed = torch.full_like(state.speed, self.target_speed)
        if isinstance(self.road_map, RoundaboutMap):
            should_yield = self.should_yield(state)
            desired_speed = torch.where(
                should_yield, torch.zeros_like(desired_speed), desired_speed
            )

        accel = self.speed_gain * (desired_speed - state.speed)
        steer = self.steer_gain * heading_error

        accel = torch.where(state.active, accel, torch.zeros_like(accel))
        steer = torch.where(state.active, steer, torch.zeros_like(steer))

        return Action(accel=accel, steer=steer)


class LaneKeepPolicy(BasePolicy):
    def __init__(
        self,
        road_map: BaseMap,
        target_speed: float = 8.0,
        speed_gain: float = 1.0,
        steer_gain: float = 2.0,
        lateral_gain: float = 1.5,
        slowdown_gain: float = 0.4,
    ) -> None:
        self.road_map = road_map
        self.target_speed = target_speed
        self.speed_gain = speed_gain
        self.steer_gain = steer_gain
        self.lateral_gain = lateral_gain
        self.slowdown_gain = slowdown_gain

    def act(self, obs: torch.Tensor, state: VehicleState) -> Action:
        lane_heading = self.road_map.lane_heading(state.pos)
        heading_error = wrap_angle(lane_heading - state.heading)

        dl, dr = self.road_map.distance_to_boundaries(state.pos)
        offset = 0.5 * (dr - dl)
        lane_half = 0.5 * (dl + dr)
        lane_half = torch.clamp(lane_half, min=1e-3)
        offset_norm = torch.clamp(offset / lane_half, -1.0, 1.0)

        desired_speed = self.target_speed * (1.0 - self.slowdown_gain * offset_norm.abs())
        accel = self.speed_gain * (desired_speed - state.speed)
        steer = self.steer_gain * heading_error - self.lateral_gain * offset_norm

        accel = torch.where(state.active, accel, torch.zeros_like(accel))
        steer = torch.where(state.active, steer, torch.zeros_like(steer))

        return Action(accel=accel, steer=steer)
