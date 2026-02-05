from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from .config import SimulationConfig
from .kinematics import KinematicBicycleModel
from .maps import BaseMap
from .observation import ObservationModel
from .policy import BasePolicy
from .rewards import RewardFunction
from .state import Action, VehicleState


@dataclass
class StepResult:
    state: VehicleState
    obs: torch.Tensor
    reward: torch.Tensor
    info: Dict[str, torch.Tensor]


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
        self.observation_model = ObservationModel(config.observation, road_map)

        self._generator = torch.Generator(device=self.device)
        if config.seed is not None:
            self._generator.manual_seed(config.seed)

    def reset(
        self,
        batch_size: Optional[int] = None,
        num_vehicles: Optional[int] = None,
    ) -> VehicleState:
        b = batch_size or self.config.batch_size
        n = num_vehicles or self.config.num_vehicles

        pos, heading = self.road_map.sample_positions(b, n, self.device, self._generator)

        length = (
            torch.randn((b, n), device=self.device, generator=self._generator)
            * self.config.geometry.length_std
            + self.config.geometry.length_mean
        )
        width = (
            torch.randn((b, n), device=self.device, generator=self._generator)
            * self.config.geometry.width_std
            + self.config.geometry.width_mean
        )
        length = torch.clamp(length, 3.5, 6.0)
        width = torch.clamp(width, 1.5, 2.5)

        speed = torch.rand((b, n), device=self.device, generator=self._generator) * (
            self.config.reward.target_speed * 1.5
        )

        active = torch.ones((b, n), device=self.device, dtype=torch.bool)

        state = VehicleState(
            pos=pos,
            heading=heading,
            speed=speed,
            length=length,
            width=width,
            active=active,
            s=None,
        )
        return state

    def step(self, state: VehicleState) -> StepResult:
        obs = self.observation_model.compute(state)
        action = self.policy.act(obs, state)
        next_state = self.kinematics.step(state, action, self.config.dt)
        reward, info = self.reward_fn.compute(next_state, self.config.dt)
        return StepResult(state=next_state, obs=obs, reward=reward, info=info)

    def rollout(self, state: VehicleState, steps: int) -> List[StepResult]:
        results: List[StepResult] = []
        current = state
        for _ in range(steps):
            result = self.step(current)
            results.append(result)
            current = result.state
        return results
