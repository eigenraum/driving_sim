from __future__ import annotations

import torch

from .config import RewardConfig, VehicleGeometry
from .maps import BaseMap
from .state import Action, VehicleState


class RewardFunction:
    def __init__(self, config: RewardConfig, road_map: BaseMap, geometry: VehicleGeometry) -> None:
        self.config = config
        self.road_map = road_map
        self.geometry = geometry

    def compute(
        self, state: VehicleState, action: Action, dt: float
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        dl, dr = self.road_map.distance_to_boundaries(state.pos)
        offroad = (dl < 0) | (dr < 0)
        collision = self.collision_mask(state)

        if self.config.mode == "sackmann_single":
            reward, info = self._sackmann_single(state, action, offroad)
        elif self.config.mode == "baseline":
            reward, info = self._baseline(state, dt, collision, dl, dr)
        else:
            raise ValueError(f"Unknown reward mode: {self.config.mode}")

        reward = torch.where(state.active, reward, torch.zeros_like(reward))

        info["collision"] = collision
        info["offroad"] = offroad
        return reward, info

    def _baseline(
        self,
        state: VehicleState,
        dt: float,
        collision: torch.Tensor,
        dl: torch.Tensor,
        dr: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        lane_dir = self.road_map.lane_direction(state.pos)
        velocity = torch.stack(
            [state.speed * torch.cos(state.heading), state.speed * torch.sin(state.heading)],
            dim=-1,
        )
        forward_speed = (velocity * lane_dir).sum(dim=-1)
        progress = forward_speed * dt

        lateral_offset = 0.5 * (dr - dl)
        lane_penalty = torch.abs(lateral_offset)

        speed_penalty = torch.abs(state.speed - self.config.target_speed)

        reward = (
            self.config.progress_weight * progress
            - self.config.lane_keep_weight * lane_penalty
            - self.config.speed_weight * speed_penalty
            - self.config.collision_weight * collision
        )

        info = {
            "progress": progress,
            "lane_penalty": lane_penalty,
            "speed_penalty": speed_penalty,
        }
        return reward, info

    def _sackmann_single(
        self, state: VehicleState, action: Action, offroad: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        speed = state.speed
        vel_term = self.config.vel_weight * torch.log(
            torch.clamp(speed, min=self.config.vel_epsilon)
        )

        accel_long = action.accel
        steer = action.steer
        lf = self.geometry.lf
        lr = self.geometry.lr
        beta = torch.atan((lr / (lf + lr)) * torch.tan(steer))
        heading_dot = speed * torch.sin(beta) / lr
        accel_lat = speed * heading_dot

        accel_penalty = self.config.acc_weight * (accel_long**2 + accel_lat**2)
        offtrack = offroad.float() * self.config.offtrack_penalty

        reward = vel_term - accel_penalty + offtrack

        info = {
            "vel_term": vel_term,
            "accel_long": accel_long,
            "accel_lat": accel_lat,
            "accel_penalty": accel_penalty,
            "offtrack": offtrack,
        }
        return reward, info

    def collision_mask(self, state: VehicleState) -> torch.Tensor:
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
