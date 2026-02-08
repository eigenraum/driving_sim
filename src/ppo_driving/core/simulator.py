from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import SimulationConfig
from .initialization import random_state
from .kinematics import KinematicBicycleModel
from .maps import BaseMap
from .observation import FeatureObservationModel, RayObservationModel
from .policy import BasePolicy
from .rewards import RewardFunction
from .state import Action, VehicleState


@dataclass
class StepResult:
    state: VehicleState
    obs: torch.Tensor
    reward: torch.Tensor
    info: dict[str, torch.Tensor]
    action: Action


class Simulator:
    def __init__(
        self,
        config: SimulationConfig,
        road_map: BaseMap,
        policy: BasePolicy,
        reward_fn: RewardFunction,
    ) -> None:
        self.config = config
        self.road_map = road_map
        self.policy = policy
        self.reward_fn = reward_fn
        self.device = torch.device(config.device)

        self.kinematics = KinematicBicycleModel(config.geometry, config.limits)
        if config.observation_type == "ray":
            self.observation_model = RayObservationModel(config.ray_observation, road_map)
        else:
            self.observation_model = FeatureObservationModel(config.observation, road_map)

        self._generator = torch.Generator(device=self.device)
        if config.seed is not None:
            self._generator.manual_seed(config.seed)

    def reset(
        self,
        batch_size: int | None = None,
        num_vehicles: int | None = None,
    ) -> VehicleState:
        b = batch_size or self.config.batch_size
        n = num_vehicles or self.config.num_vehicles

        return random_state(self.config, self.road_map, self.device, self._generator, b, n)

    def step(self, state: VehicleState) -> StepResult:
        obs = self.observation_model.compute(state)
        action = self.policy.act(obs, state)
        limits = self.config.limits
        action = Action(
            accel=torch.clamp(action.accel, limits.min_accel, limits.max_accel),
            steer=torch.clamp(action.steer, -limits.max_steer, limits.max_steer),
        )
        next_state = self.kinematics.step(state, action, self.config.dt)
        reward, info = self.reward_fn.compute(next_state, action, self.config.dt)
        return StepResult(state=next_state, obs=obs, reward=reward, info=info, action=action)

    def rollout(self, state: VehicleState, steps: int) -> list[StepResult]:
        results: list[StepResult] = []
        current = state
        for _ in range(steps):
            result = self.step(current)
            results.append(result)
            current = result.state
        return results
