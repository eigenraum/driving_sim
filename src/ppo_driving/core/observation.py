from __future__ import annotations

import torch

from .config import ObservationConfig
from .maps import BaseMap
from .relations import compute_preceding
from .state import VehicleState
from .utils import wrap_angle


class ObservationModel:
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

        lookahead = torch.tensor(self.config.lookahead_distances, device=device).view(1, 1, -1)
        s_look = s.unsqueeze(-1) + lookahead
        track_len = self.road_map.length()
        if self.road_map.wrap:
            s_look = torch.remainder(s_look, track_len)

        lane_heading = self.road_map.lane_heading_at_s(s_look)
        phi = wrap_angle(state.heading.unsqueeze(-1) - lane_heading)
        curvature = self.road_map.curvature_at_s(s_look)

        # Preceding vehicle
        idx, dist = compute_preceding(
            s, active, track_length=track_len if self.road_map.wrap else None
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
