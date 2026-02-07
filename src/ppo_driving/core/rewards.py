from __future__ import annotations

import torch

from .config import RewardConfig, VehicleGeometry
from .maps import BaseMap
from .relations import compute_preceding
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
        elif self.config.mode == "sackmann_multi":
            reward, info = self._sackmann_multi(state, action, offroad, collision)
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

        acc_weight = self._pref_tensor(state.pref_acc_weight, self.config.acc_weight, speed)
        accel_penalty = acc_weight * (accel_long**2 + accel_lat**2)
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

    def _sackmann_multi(
        self,
        state: VehicleState,
        action: Action,
        offroad: torch.Tensor,
        collision: torch.Tensor,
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

        acc_weight = self._pref_tensor(state.pref_acc_weight, self.config.acc_weight, speed)
        accel_penalty = acc_weight * (accel_long**2 + accel_lat**2)

        offtrack = offroad.float() * self.config.offtrack_penalty

        segment_id = self.road_map.segment_id(state.pos)
        wrap_mask = self.road_map.wrap_mask(segment_id)
        track_len = self.road_map.length() if self.road_map.wrap else None
        s_coord = self.road_map.s_coordinate(state.pos)

        idx, dist = compute_preceding(
            s_coord,
            state.active,
            track_length=track_len,
            segment_id=segment_id,
            wrap_mask=wrap_mask,
        )
        dist = torch.where(torch.isfinite(dist), dist, torch.full_like(dist, 1e6))
        idx = idx.to(torch.long)
        len_pre = torch.gather(state.length, 1, idx)
        d_pre = dist - 0.5 * (state.length + len_pre)
        d_pre = torch.clamp(d_pre, min=0.0)

        time_gap = d_pre / torch.clamp(speed, min=self.config.vel_epsilon)

        t_min = self._pref_tensor(state.pref_time_gap, self.config.time_gap_min, speed)
        d_min = self._pref_tensor(state.pref_distance, self.config.distance_min, speed)

        time_gap_penalty = torch.where(
            time_gap < t_min, torch.full_like(time_gap, self.config.time_gap_penalty), 0.0
        )
        distance_penalty = torch.where(
            d_pre < d_min, torch.full_like(d_pre, self.config.distance_penalty), 0.0
        )

        d_ccv, t_ccv, row_mask = self.road_map.closest_conflicting(state)
        row_violation = (d_ccv < d_min) | (t_ccv < t_min)
        row_penalty = torch.where(
            row_mask & row_violation,
            torch.full_like(d_ccv, self.config.row_penalty),
            0.0,
        )

        culpable = self._culpable_collision(state, segment_id, s_coord)
        coll_penalty = culpable.float() * (
            self.config.collision_base_penalty - self.config.collision_vel_weight * torch.abs(speed)
        )

        reward = (
            vel_term
            - accel_penalty
            + offtrack
            + coll_penalty
            + time_gap_penalty
            + distance_penalty
            + row_penalty
        )

        info = {
            "vel_term": vel_term,
            "accel_long": accel_long,
            "accel_lat": accel_lat,
            "accel_penalty": accel_penalty,
            "offtrack": offtrack,
            "collision": collision,
            "time_gap": time_gap,
            "d_pre": d_pre,
            "r_tg": time_gap_penalty,
            "r_dist": distance_penalty,
            "r_row": row_penalty,
            "r_coll": coll_penalty,
        }
        return reward, info

    def _pref_tensor(
        self, pref: torch.Tensor | None, default: float, like: torch.Tensor
    ) -> torch.Tensor:
        if pref is None:
            return torch.full_like(like, default)
        return pref

    def _culpable_collision(
        self, state: VehicleState, segment_id: torch.Tensor, s_coord: torch.Tensor
    ) -> torch.Tensor:
        pos = state.pos
        b, n, _ = pos.shape
        if n <= 1:
            return torch.zeros((b, n), device=pos.device, dtype=torch.bool)

        dist = torch.cdist(pos, pos)
        radii = 0.5 * state.length
        r_sum = radii.unsqueeze(-1) + radii.unsqueeze(-2)
        active_mask = state.active.unsqueeze(-1) & state.active.unsqueeze(-2)
        dist = torch.where(active_mask, dist, torch.full_like(dist, 1e6))
        dist = dist + torch.eye(n, device=pos.device).unsqueeze(0) * 1e6
        collision = dist < r_sum

        same_segment = segment_id.unsqueeze(-1) == segment_id.unsqueeze(-2)

        delta_nowrap = s_coord.unsqueeze(-2) - s_coord.unsqueeze(-1)
        delta_nowrap = torch.where(
            delta_nowrap <= 0, torch.full_like(delta_nowrap, float("inf")), delta_nowrap
        )
        if self.road_map.wrap:
            track_len = self.road_map.length()
            delta_wrap = torch.remainder(s_coord.unsqueeze(-2) - s_coord.unsqueeze(-1), track_len)
            delta_wrap = torch.where(
                delta_wrap == 0, torch.full_like(delta_wrap, float("inf")), delta_wrap
            )
            wrap_mask = self.road_map.wrap_mask(segment_id)
            wrap_pair = wrap_mask.unsqueeze(-1) & wrap_mask.unsqueeze(-2)
            delta = torch.where(wrap_pair, delta_wrap, delta_nowrap)
        else:
            delta = delta_nowrap

        ahead = torch.isfinite(delta)
        rear_end = collision & same_segment & ahead
        culpable = rear_end.any(dim=-1)

        if self.road_map.name == "roundabout":
            culpable |= self._culpable_roundabout_merge(collision, segment_id, s_coord)

        shared = collision & same_segment & ~(ahead | ahead.transpose(1, 2))
        culpable |= shared.any(dim=-1)
        return culpable

    def _culpable_roundabout_merge(
        self, collision: torch.Tensor, segment_id: torch.Tensor, s_coord: torch.Tensor
    ) -> torch.Tensor:
        if self.road_map.name != "roundabout":
            return torch.zeros(segment_id.shape, device=segment_id.device, dtype=torch.bool)

        ring_id = 0
        ring_mask = segment_id == ring_id
        arm_mask = ~ring_mask

        merge_s = self.road_map.merge_s(segment_id)
        ring_s = s_coord

        merge_s_i = merge_s.unsqueeze(-1)
        ring_s_j = ring_s.unsqueeze(-2)
        ring_dist = torch.remainder(merge_s_i - ring_s_j, self.road_map.length())

        ring_mask_j = ring_mask.unsqueeze(-2)
        arm_mask_i = arm_mask.unsqueeze(-1)
        ring_dist = torch.where(
            ring_mask_j & arm_mask_i, ring_dist, torch.full_like(ring_dist, float("inf"))
        )

        both_culpable = ring_dist < self.config.merge_culpability_distance

        arm_culpable = collision & arm_mask.unsqueeze(-1)
        ring_culpable = collision & ring_mask.unsqueeze(-1) & both_culpable.transpose(1, 2)

        return arm_culpable.any(dim=-1) | ring_culpable.any(dim=-1)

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
