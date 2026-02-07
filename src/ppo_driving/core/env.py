from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import SimulationConfig
from .initialization import random_state
from .kinematics import KinematicBicycleModel
from .maps import BaseMap
from .observation import FeatureObservationModel, ObservationModelBase, RayObservationModel
from .rewards import RewardFunction
from .state import Action, VehicleState


@dataclass
class EnvStep:
    state: VehicleState
    obs: torch.Tensor
    reward: torch.Tensor
    done: torch.Tensor
    info: dict[str, torch.Tensor]


class MultiAgentEnv:
    def __init__(
        self,
        config: SimulationConfig,
        road_map: BaseMap,
        observation_model: ObservationModelBase | None = None,
        reward_fn: RewardFunction | None = None,
    ) -> None:
        self.config = config
        self.road_map = road_map
        self.device = torch.device(config.device)
        self.kinematics = KinematicBicycleModel(config.geometry, config.limits)

        if observation_model is None:
            if config.observation_type == "ray":
                observation_model = RayObservationModel(config.ray_observation, road_map)
            else:
                observation_model = FeatureObservationModel(config.observation, road_map)
        self.observation_model = observation_model

        self.reward_fn = reward_fn or RewardFunction(config.reward, road_map, config.geometry)

        self._generator = torch.Generator(device=self.device)
        if config.seed is not None:
            self._generator.manual_seed(config.seed)

    def reset(
        self, batch_size: int | None = None, num_vehicles: int | None = None
    ) -> tuple[VehicleState, torch.Tensor]:
        state = random_state(
            self.config, self.road_map, self.device, self._generator, batch_size, num_vehicles
        )
        obs = self.observation_model.compute(state)
        return state, obs

    def observe(self, state: VehicleState) -> torch.Tensor:
        return self.observation_model.compute(state)

    def step(self, state: VehicleState, action: Action | torch.Tensor) -> EnvStep:
        if isinstance(action, torch.Tensor):
            action = Action(accel=action[..., 0], steer=action[..., 1])

        limits = self.config.limits
        action = Action(
            accel=torch.clamp(action.accel, limits.min_accel, limits.max_accel),
            steer=torch.clamp(action.steer, -limits.max_steer, limits.max_steer),
        )

        next_state = self.kinematics.step(state, action, self.config.dt)
        reward, info = self.reward_fn.compute(next_state, action, self.config.dt)
        done = self._done_mask(next_state, info)
        obs = self.observation_model.compute(next_state)
        return EnvStep(state=next_state, obs=obs, reward=reward, done=done, info=info)

    def reset_done(self, state: VehicleState, done: torch.Tensor) -> VehicleState:
        mask = done.bool()
        if not mask.any():
            return state

        batch_size, num_vehicles = state.pos.shape[:2]
        new_state = random_state(
            self.config,
            self.road_map,
            self.device,
            self._generator,
            batch_size=batch_size,
            num_vehicles=num_vehicles,
        )

        state.pos = torch.where(mask.unsqueeze(-1), new_state.pos, state.pos)
        state.heading = torch.where(mask, new_state.heading, state.heading)
        state.speed = torch.where(mask, new_state.speed, state.speed)
        state.length = torch.where(mask, new_state.length, state.length)
        state.width = torch.where(mask, new_state.width, state.width)
        state.active = torch.where(mask, new_state.active, state.active)
        state.s = None
        if state.pref_time_gap is not None and new_state.pref_time_gap is not None:
            state.pref_time_gap = torch.where(mask, new_state.pref_time_gap, state.pref_time_gap)
        if state.pref_distance is not None and new_state.pref_distance is not None:
            state.pref_distance = torch.where(mask, new_state.pref_distance, state.pref_distance)
        if state.pref_acc_weight is not None and new_state.pref_acc_weight is not None:
            state.pref_acc_weight = torch.where(
                mask, new_state.pref_acc_weight, state.pref_acc_weight
            )
        return state

    def _done_mask(self, state: VehicleState, info: dict[str, torch.Tensor]) -> torch.Tensor:
        dl, dr = self.road_map.distance_to_boundaries(state.pos)
        offroad = (dl < 0) | (dr < 0)
        collision = info.get("collision", torch.zeros_like(offroad)) > 0
        done = offroad | collision
        done = torch.where(state.active, done, torch.zeros_like(done))
        return done
