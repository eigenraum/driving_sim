from __future__ import annotations

import torch

from .config import RewardConfig
from .maps import BaseMap
from .state import VehicleState


class RewardFunction:
    def __init__(self, config: RewardConfig, road_map: BaseMap) -> None:
        self.config = config
        self.road_map = road_map

    def compute(
        self, state: VehicleState, dt: float
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Forward progress along lane direction
        lane_dir = self.road_map.lane_direction(state.pos)
        velocity = torch.stack(
            [state.speed * torch.cos(state.heading), state.speed * torch.sin(state.heading)],
            dim=-1,
        )
        forward_speed = (velocity * lane_dir).sum(dim=-1)
        progress = forward_speed * dt

        # Lane keeping: estimate lateral offset using distances to boundaries
        dl, dr = self.road_map.distance_to_boundaries(state.pos)
        lateral_offset = 0.5 * (dr - dl)
        lane_penalty = torch.abs(lateral_offset)

        # Speed tracking
        speed_penalty = torch.abs(state.speed - self.config.target_speed)

        # Collision detection (circle approximation)
        collision = self._collision_mask(state)

        reward = (
            self.config.progress_weight * progress
            - self.config.lane_keep_weight * lane_penalty
            - self.config.speed_weight * speed_penalty
            - self.config.collision_weight * collision
        )

        reward = torch.where(state.active, reward, torch.zeros_like(reward))

        info = {
            "progress": progress,
            "lane_penalty": lane_penalty,
            "speed_penalty": speed_penalty,
            "collision": collision,
        }
        return reward, info

    def _collision_mask(self, state: VehicleState) -> torch.Tensor:
        pos = state.pos
        b, n, _ = pos.shape
        if n <= 1:
            return torch.zeros((b, n), device=pos.device)

        dist = torch.cdist(pos, pos)
        radii = 0.5 * state.length
        r_sum = radii.unsqueeze(-1) + radii.unsqueeze(-2)
        active_mask = state.active.unsqueeze(-1) & state.active.unsqueeze(-2)
        dist = torch.where(active_mask, dist, torch.full_like(dist, 1e6))
        # ignore self-distances
        dist = dist + torch.eye(n, device=pos.device).unsqueeze(0) * 1e6
        collision = dist < r_sum
        collision_any = collision.any(dim=-1).float()
        return collision_any
