from __future__ import annotations

import torch

from .config import ObservationConfig, RayObservationConfig
from .maps import BaseMap, CircleMap, RoundaboutMap, StraightMap
from .relations import compute_preceding
from .state import VehicleState
from .utils import unit_vector, wrap_angle


class ObservationModelBase:
    def compute(self, state: VehicleState) -> torch.Tensor:
        raise NotImplementedError


class FeatureObservationModel(ObservationModelBase):
    def __init__(self, config: ObservationConfig, road_map: BaseMap) -> None:
        self.config = config
        self.road_map = road_map

    def compute(self, state: VehicleState) -> torch.Tensor:
        device = state.pos.device
        b, n, _ = state.pos.shape
        active = state.active

        # Map-relative features
        dl, dr = self.road_map.distance_to_boundaries(state.pos)
        dl = torch.clamp(dl, -self.config.boundary_max, self.config.boundary_max)
        dr = torch.clamp(dr, -self.config.boundary_max, self.config.boundary_max)

        s = self.road_map.s_coordinate(state.pos)
        state.s = s
        segment_id = self.road_map.segment_id(state.pos)

        lookahead = torch.tensor(self.config.lookahead_distances, device=device).view(1, 1, -1)
        s_look = s.unsqueeze(-1) + lookahead
        track_len = self.road_map.length()
        if self.road_map.wrap:
            wrap_mask = self.road_map.wrap_mask(segment_id).unsqueeze(-1)
            s_look = torch.where(wrap_mask, torch.remainder(s_look, track_len), s_look)

        segment_look = segment_id.unsqueeze(-1).expand_as(s_look)
        lane_heading = self.road_map.lane_heading_at_s(s_look, segment_look)
        phi = wrap_angle(state.heading.unsqueeze(-1) - lane_heading)
        curvature = self.road_map.curvature_at_s(s_look, segment_look)

        # Preceding vehicle
        wrap_mask = self.road_map.wrap_mask(segment_id)
        idx, dist = compute_preceding(
            s,
            active,
            track_length=track_len if self.road_map.wrap else None,
            segment_id=segment_id,
            wrap_mask=wrap_mask,
        )
        idx = idx.to(torch.long)
        v_pre = torch.gather(state.speed, 1, idx)
        len_pre = torch.gather(state.length, 1, idx)
        has_pre = torch.isfinite(dist) & active
        d_pre = dist - 0.5 * (state.length + len_pre)
        d_pre = torch.clamp(d_pre, min=0.0)

        v_pre_default = torch.where(active, state.speed, torch.zeros_like(state.speed))
        v_pre = torch.where(has_pre, v_pre, v_pre_default)
        d_pre = torch.where(has_pre, d_pre, torch.full_like(d_pre, self.config.d_pre_default))

        # Defaults for conflict / non-priority features
        d_yield = torch.full((b, n), self.config.d_yield_default, device=device)
        v_confl = torch.full((b, n), self.config.v_confl_default, device=device)
        d_confl = torch.full((b, n), self.config.d_confl_default, device=device)
        psi_confl = torch.full((b, n), self.config.psi_confl_default, device=device)
        v_confl2 = torch.full((b, n), self.config.v_confl2_default, device=device)
        d_confl2 = torch.full((b, n), self.config.d_confl2_default, device=device)
        d_merge = torch.full((b, n), self.config.d_merge_default, device=device)
        v_nonpr = torch.full((b, n), self.config.v_nonpr_default, device=device)
        d_nonpr = torch.full((b, n), self.config.d_nonpr_default, device=device)

        # Clip key distances
        d_pre = torch.clamp(d_pre, 0.0, self.config.d_pre_max)
        d_yield = torch.clamp(d_yield, 0.0, self.config.d_yield_max)
        d_confl = torch.clamp(d_confl, 0.0, self.config.d_confl_max)
        d_confl2 = torch.clamp(d_confl2, 0.0, self.config.d_confl_max)
        d_merge = torch.clamp(d_merge, 0.0, self.config.d_merge_max)
        d_nonpr = torch.clamp(d_nonpr, 0.0, self.config.d_nonpr_max)

        # Assemble observation vector (Table 3.1 order)
        features = [
            state.speed,
            dl,
            dr,
            phi[..., 0],
            phi[..., 1],
            phi[..., 2],
            phi[..., 3],
            curvature[..., 0],
            curvature[..., 1],
            curvature[..., 2],
            curvature[..., 3],
            v_pre,
            d_pre,
            d_yield,
            v_confl,
            d_confl,
            psi_confl,
            v_confl2,
            d_confl2,
            d_merge,
            v_nonpr,
            d_nonpr,
        ]
        if self.config.include_preferences and state.pref_time_gap is not None:
            features.extend([state.pref_time_gap, state.pref_distance, state.pref_acc_weight])
        obs = torch.stack(features, dim=-1)

        # Mask inactive vehicles
        obs = torch.where(active.unsqueeze(-1), obs, torch.zeros_like(obs))

        if (
            self.config.standardize
            and self.config.means is not None
            and self.config.stds is not None
        ):
            means = torch.tensor(self.config.means, device=device).view(1, 1, -1)
            stds = torch.tensor(self.config.stds, device=device).view(1, 1, -1)
            stds = torch.where(stds == 0, torch.ones_like(stds), stds)
            obs = (obs - means) / stds

        return obs


class RayObservationModel(ObservationModelBase):
    def __init__(self, config: RayObservationConfig, road_map: BaseMap) -> None:
        self.config = config
        self.road_map = road_map
        self.registered_angles = torch.linspace(
            -config.fov / 2.0, config.fov / 2.0, config.num_rays
        )

    def compute(self, state: VehicleState) -> torch.Tensor:
        device = state.pos.device
        active = state.active

        angles = self.registered_angles.to(device)
        ray_angles = state.heading.unsqueeze(-1) + angles.view(1, 1, -1)
        ray_dirs = torch.stack([torch.cos(ray_angles), torch.sin(ray_angles)], dim=-1)
        ray_dirs = unit_vector(ray_dirs)

        vehicle_hits = self._ray_vehicle_distances(state, ray_dirs)
        boundary_hits = self._ray_boundary_distances(state, ray_dirs)

        vehicle_hits = torch.clamp(vehicle_hits, 0.0, self.config.max_range)
        boundary_hits = torch.clamp(boundary_hits, 0.0, self.config.max_range)

        if self.config.normalize:
            vehicle_hits = vehicle_hits / self.config.max_range
            boundary_hits = boundary_hits / self.config.max_range

        features = [vehicle_hits, boundary_hits]
        if self.config.include_speed:
            speed = state.speed.unsqueeze(-1)
            if self.config.normalize:
                speed = speed / max(self.config.max_range, 1.0)
            features.append(speed)

        obs = torch.cat(features, dim=-1)
        obs = torch.where(active.unsqueeze(-1), obs, torch.zeros_like(obs))
        return obs

    def _ray_vehicle_distances(self, state: VehicleState, ray_dirs: torch.Tensor) -> torch.Tensor:
        pos = state.pos
        b, n, _ = pos.shape
        r = 0.5 * torch.max(state.length, state.width)

        pos_i = pos.unsqueeze(2)  # [B, N, 1, 2]
        pos_j = pos.unsqueeze(1)  # [B, 1, N, 2]
        oc = pos_j - pos_i  # [B, N, N, 2]
        oc = oc.unsqueeze(-2)  # [B, N, N, 1, 2]
        dirs = ray_dirs.unsqueeze(2)  # [B, N, 1, R, 2]

        t_ca = (oc * dirs).sum(dim=-1)  # [B, N, N, R]
        oc2 = (oc * oc).sum(dim=-1)  # [B, N, N, 1]
        d2 = oc2 - t_ca**2

        r_j = r.unsqueeze(1).unsqueeze(-1)  # [B, 1, N, 1]
        r2 = r_j**2

        t_hc = torch.sqrt(torch.clamp(r2 - d2, min=0.0))
        t0 = t_ca - t_hc
        t1 = t_ca + t_hc
        t = torch.where(t0 > 0, t0, t1)

        hit = (d2 <= r2) & (t_ca >= 0)

        eye = torch.eye(n, device=pos.device, dtype=torch.bool).view(1, n, n, 1)
        hit = hit & (~eye)

        active_i = state.active.unsqueeze(-1).unsqueeze(-1)
        active_j = state.active.unsqueeze(1).unsqueeze(-1)
        hit = hit & active_i & active_j

        t = torch.where(hit, t, torch.full_like(t, float("inf")))
        dist, _ = torch.min(t, dim=2)
        dist = torch.where(torch.isfinite(dist), dist, torch.full_like(dist, self.config.max_range))
        return dist

    def _ray_boundary_distances(self, state: VehicleState, ray_dirs: torch.Tensor) -> torch.Tensor:
        if isinstance(self.road_map, StraightMap):
            return self._ray_straight_boundaries(state, ray_dirs)
        if isinstance(self.road_map, CircleMap):
            return self._ray_circle_boundaries(state, ray_dirs)
        if isinstance(self.road_map, RoundaboutMap):
            return self._ray_roundabout_boundaries(state, ray_dirs)
        return torch.full(ray_dirs.shape[:-1], self.config.max_range, device=ray_dirs.device)

    def _ray_straight_boundaries(self, state: VehicleState, ray_dirs: torch.Tensor) -> torch.Tensor:
        pos = state.pos
        y = pos[..., 1].unsqueeze(-1)
        dy = ray_dirs[..., 1]
        half = self.road_map.lane_width / 2.0
        y_top = half
        y_bottom = -half

        eps = 1e-6
        dy_safe = torch.where(torch.abs(dy) < eps, torch.full_like(dy, eps), dy)

        t_top = (y_top - y) / dy_safe
        t_bottom = (y_bottom - y) / dy_safe
        t_top = torch.where(t_top >= 0, t_top, torch.full_like(t_top, float("inf")))
        t_bottom = torch.where(t_bottom >= 0, t_bottom, torch.full_like(t_bottom, float("inf")))

        dist = torch.minimum(t_top, t_bottom)
        dist = torch.where(torch.isfinite(dist), dist, torch.full_like(dist, self.config.max_range))
        return dist

    def _ray_circle_boundaries(self, state: VehicleState, ray_dirs: torch.Tensor) -> torch.Tensor:
        pos = state.pos.unsqueeze(-2)
        dirs = ray_dirs

        inner = self.road_map.radius - (self.road_map.lane_width / 2.0)
        outer = self.road_map.radius + (self.road_map.lane_width / 2.0)

        dist_inner = self._ray_circle_intersection(pos, dirs, inner)
        dist_outer = self._ray_circle_intersection(pos, dirs, outer)

        dist = torch.minimum(dist_inner, dist_outer)
        dist = torch.where(torch.isfinite(dist), dist, torch.full_like(dist, self.config.max_range))
        return dist

    def _ray_circle_intersection(
        self, pos: torch.Tensor, dirs: torch.Tensor, radius: float
    ) -> torch.Tensor:
        oc2 = (pos * pos).sum(dim=-1)
        t_ca = (pos * dirs).sum(dim=-1)
        d2 = oc2 - t_ca**2
        r2 = radius**2
        t_hc = torch.sqrt(torch.clamp(r2 - d2, min=0.0))
        t0 = -t_ca - t_hc
        t1 = -t_ca + t_hc
        t = torch.where(t0 > 0, t0, t1)
        hit = (d2 <= r2) & (t >= 0)
        t = torch.where(hit, t, torch.full_like(t, float("inf")))
        return t

    def _ray_roundabout_boundaries(
        self, state: VehicleState, ray_dirs: torch.Tensor
    ) -> torch.Tensor:
        pos = state.pos
        pos_expanded = pos.unsqueeze(-2)
        inner = self.road_map.radius - (self.road_map.lane_width / 2.0)
        outer = self.road_map.radius + (self.road_map.lane_width / 2.0)

        dist_inner = self._ray_circle_intersection(pos_expanded, ray_dirs, inner)
        dist_outer = self._ray_circle_intersection(pos_expanded, ray_dirs, outer)

        x0 = pos[..., 0].unsqueeze(-1)
        y0 = pos[..., 1].unsqueeze(-1)
        dx = ray_dirs[..., 0]
        dy = ray_dirs[..., 1]

        arm_half = self.road_map.arm_width / 2.0
        r = self.road_map.radius
        arm = self.road_map.arm_length

        eps = 1e-6
        dx_safe = torch.where(torch.abs(dx) < eps, torch.full_like(dx, eps), dx)
        dy_safe = torch.where(torch.abs(dy) < eps, torch.full_like(dy, eps), dy)

        def vertical(x_line: float, y_min: float, y_max: float) -> torch.Tensor:
            t = (x_line - x0) / dx_safe
            y_hit = y0 + t * dy
            hit = (t >= 0) & (y_hit >= y_min) & (y_hit <= y_max)
            return torch.where(hit, t, torch.full_like(t, float("inf")))

        def horizontal(y_line: float, x_min: float, x_max: float) -> torch.Tensor:
            t = (y_line - y0) / dy_safe
            x_hit = x0 + t * dx
            hit = (t >= 0) & (x_hit >= x_min) & (x_hit <= x_max)
            return torch.where(hit, t, torch.full_like(t, float("inf")))

        # Arm side boundaries
        east_top = horizontal(arm_half, r, r + arm)
        east_bottom = horizontal(-arm_half, r, r + arm)
        west_top = horizontal(arm_half, -r - arm, -r)
        west_bottom = horizontal(-arm_half, -r - arm, -r)
        north_left = vertical(-arm_half, r, r + arm)
        north_right = vertical(arm_half, r, r + arm)
        south_left = vertical(-arm_half, -r - arm, -r)
        south_right = vertical(arm_half, -r - arm, -r)

        # Arm end caps
        east_end = vertical(r + arm, -arm_half, arm_half)
        west_end = vertical(-r - arm, -arm_half, arm_half)
        north_end = horizontal(r + arm, -arm_half, arm_half)
        south_end = horizontal(-r - arm, -arm_half, arm_half)

        # Remove ring hits inside arm openings
        def mask_opening(dist: torch.Tensor) -> torch.Tensor:
            x_hit = x0 + dist * dx
            y_hit = y0 + dist * dy
            opening = (
                ((x_hit >= 0) & (torch.abs(y_hit) <= arm_half))
                | ((x_hit <= 0) & (torch.abs(y_hit) <= arm_half))
                | ((y_hit >= 0) & (torch.abs(x_hit) <= arm_half))
                | ((y_hit <= 0) & (torch.abs(x_hit) <= arm_half))
            )
            return torch.where(opening, torch.full_like(dist, float("inf")), dist)

        dist_inner = mask_opening(dist_inner)
        dist_outer = mask_opening(dist_outer)

        dist = torch.min(
            torch.stack(
                [
                    dist_inner,
                    dist_outer,
                    east_top,
                    east_bottom,
                    west_top,
                    west_bottom,
                    north_left,
                    north_right,
                    south_left,
                    south_right,
                    east_end,
                    west_end,
                    north_end,
                    south_end,
                ],
                dim=0,
            ),
            dim=0,
        ).values
        dist = torch.where(torch.isfinite(dist), dist, torch.full_like(dist, self.config.max_range))
        return dist


ObservationModel = FeatureObservationModel
