from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from .utils import unit_vector, wrap_angle

if TYPE_CHECKING:
    from .state import VehicleState


class BaseMap:
    name: str = "base"
    wrap: bool = False

    def __init__(self, lane_width: float = 7.0) -> None:
        self.lane_width = lane_width

    def sample_positions(
        self,
        batch_size: int,
        num_vehicles: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def lane_direction(self, pos: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def lane_heading(self, pos: torch.Tensor) -> torch.Tensor:
        direction = self.lane_direction(pos)
        return torch.atan2(direction[..., 1], direction[..., 0])

    def lane_heading_at_s(
        self, s: torch.Tensor, segment_id: torch.Tensor | None = None
    ) -> torch.Tensor:
        raise NotImplementedError

    def curvature_at_s(
        self, s: torch.Tensor, segment_id: torch.Tensor | None = None
    ) -> torch.Tensor:
        raise NotImplementedError

    def s_coordinate(self, pos: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def distance_to_boundaries(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def segment_id(self, pos: torch.Tensor) -> torch.Tensor:
        return torch.zeros(pos.shape[:-1], device=pos.device, dtype=torch.long)

    def wrap_mask(self, segment_id: torch.Tensor) -> torch.Tensor:
        return torch.full_like(segment_id, self.wrap, dtype=torch.bool)

    def closest_conflicting(
        self, state: VehicleState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = state.pos.device
        shape = state.pos.shape[:2]
        inf = torch.full(shape, float("inf"), device=device)
        mask = torch.zeros(shape, device=device, dtype=torch.bool)
        return inf, inf, mask

    def merge_s(self, segment_id: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(segment_id, dtype=torch.float)

    def length(self) -> float:
        raise NotImplementedError

    def centerline_paths(self, num_points: int = 200) -> list[torch.Tensor]:
        return []


class StraightMap(BaseMap):
    name = "straight"
    wrap = False

    def __init__(self, length: float = 200.0, lane_width: float = 7.0) -> None:
        super().__init__(lane_width=lane_width)
        self._length = length

    def sample_positions(
        self,
        batch_size: int,
        num_vehicles: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = (
            torch.rand((batch_size, num_vehicles), device=device, generator=generator)
            * self._length
        )
        y = torch.rand((batch_size, num_vehicles), device=device, generator=generator) * (
            self.lane_width * 0.8
        ) - (self.lane_width * 0.4)
        pos = torch.stack([x, y], dim=-1)
        heading = torch.zeros((batch_size, num_vehicles), device=device)
        heading = (
            heading
            + torch.randn((batch_size, num_vehicles), device=device, generator=generator) * 0.05
        )
        return pos, heading

    def lane_direction(self, pos: torch.Tensor) -> torch.Tensor:
        direction = torch.zeros_like(pos)
        direction[..., 0] = 1.0
        return direction

    def lane_heading_at_s(
        self, s: torch.Tensor, segment_id: torch.Tensor | None = None
    ) -> torch.Tensor:
        return torch.zeros_like(s)

    def curvature_at_s(
        self, s: torch.Tensor, segment_id: torch.Tensor | None = None
    ) -> torch.Tensor:
        return torch.zeros_like(s)

    def s_coordinate(self, pos: torch.Tensor) -> torch.Tensor:
        return pos[..., 0]

    def distance_to_boundaries(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = pos[..., 1]
        half = self.lane_width / 2.0
        dl = half - y
        dr = y + half
        return dl, dr

    def length(self) -> float:
        return self._length

    def centerline_paths(self, num_points: int = 200) -> list[torch.Tensor]:
        num = max(2, int(num_points))
        xs = torch.linspace(0.0, self._length, num)
        ys = torch.zeros_like(xs)
        return [torch.stack([xs, ys], dim=-1)]


class CircleMap(BaseMap):
    name = "circle"
    wrap = True

    def __init__(
        self, radius: float = 25.0, lane_width: float = 7.0, clockwise: bool = False
    ) -> None:
        super().__init__(lane_width=lane_width)
        self.radius = radius
        self.clockwise = clockwise
        self._length = 2.0 * math.pi * radius

    def sample_positions(
        self,
        batch_size: int,
        num_vehicles: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        angle = (
            torch.rand((batch_size, num_vehicles), device=device, generator=generator)
            * 2.0
            * math.pi
        )
        radial_offset = torch.rand(
            (batch_size, num_vehicles), device=device, generator=generator
        ) * (self.lane_width * 0.8) - (self.lane_width * 0.4)
        r = self.radius + radial_offset
        x = r * torch.cos(angle)
        y = r * torch.sin(angle)
        pos = torch.stack([x, y], dim=-1)
        heading = angle + (math.pi / 2.0)
        if self.clockwise:
            heading = angle - (math.pi / 2.0)
        heading = (
            heading
            + torch.randn((batch_size, num_vehicles), device=device, generator=generator) * 0.05
        )
        return pos, heading

    def lane_direction(self, pos: torch.Tensor) -> torch.Tensor:
        x = pos[..., 0]
        y = pos[..., 1]
        angle = torch.atan2(y, x)
        if self.clockwise:
            direction = torch.stack([torch.sin(angle), -torch.cos(angle)], dim=-1)
        else:
            direction = torch.stack([-torch.sin(angle), torch.cos(angle)], dim=-1)
        return unit_vector(direction)

    def lane_heading_at_s(
        self, s: torch.Tensor, segment_id: torch.Tensor | None = None
    ) -> torch.Tensor:
        angle = s / self.radius
        heading = angle - (math.pi / 2.0) if self.clockwise else angle + (math.pi / 2.0)
        return heading

    def curvature_at_s(
        self, s: torch.Tensor, segment_id: torch.Tensor | None = None
    ) -> torch.Tensor:
        curvature = torch.ones_like(s) / self.radius
        if self.clockwise:
            curvature = -curvature
        return curvature

    def s_coordinate(self, pos: torch.Tensor) -> torch.Tensor:
        angle = torch.atan2(pos[..., 1], pos[..., 0])
        angle = torch.remainder(angle, 2.0 * math.pi)
        if self.clockwise:
            angle = torch.remainder(2.0 * math.pi - angle, 2.0 * math.pi)
        return angle * self.radius

    def distance_to_boundaries(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r = torch.sqrt(pos[..., 0] ** 2 + pos[..., 1] ** 2)
        inner = self.radius - (self.lane_width / 2.0)
        outer = self.radius + (self.lane_width / 2.0)
        dl = outer - r
        dr = r - inner
        return dl, dr

    def length(self) -> float:
        return self._length

    def centerline_paths(self, num_points: int = 200) -> list[torch.Tensor]:
        num = max(8, int(num_points))
        angles = torch.linspace(0.0, 2.0 * math.pi, num)
        x = self.radius * torch.cos(angles)
        y = self.radius * torch.sin(angles)
        return [torch.stack([x, y], dim=-1)]


class OvalMap(BaseMap):
    name = "oval"
    wrap = True

    def __init__(
        self,
        straight_length: float = 150.0,
        radius: float = 15.0,
        lane_width: float = 5.0,
        clockwise: bool = False,
    ) -> None:
        super().__init__(lane_width=lane_width)
        self.straight_length = straight_length
        self.radius = radius
        self.clockwise = clockwise
        self._length = 2.0 * straight_length + 2.0 * math.pi * radius

    def sample_positions(
        self,
        batch_size: int,
        num_vehicles: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s = (
            torch.rand((batch_size, num_vehicles), device=device, generator=generator)
            * self._length
        )
        heading, center, _ = self._centerline_from_s(s)
        lateral = torch.rand((batch_size, num_vehicles), device=device, generator=generator) * (
            self.lane_width * 0.8
        ) - (self.lane_width * 0.4)
        normal = torch.stack([-torch.sin(heading), torch.cos(heading)], dim=-1)
        pos = center + normal * lateral.unsqueeze(-1)
        heading = (
            heading
            + torch.randn((batch_size, num_vehicles), device=device, generator=generator) * 0.05
        )
        return pos, heading

    def lane_direction(self, pos: torch.Tensor) -> torch.Tensor:
        heading, _, _ = self._centerline_from_pos(pos)
        return unit_vector(torch.stack([torch.cos(heading), torch.sin(heading)], dim=-1))

    def lane_heading_at_s(
        self, s: torch.Tensor, segment_id: torch.Tensor | None = None
    ) -> torch.Tensor:
        heading, _, _ = self._centerline_from_s(s)
        return heading

    def curvature_at_s(
        self, s: torch.Tensor, segment_id: torch.Tensor | None = None
    ) -> torch.Tensor:
        _, _, curvature = self._centerline_from_s(s)
        return curvature

    def s_coordinate(self, pos: torch.Tensor) -> torch.Tensor:
        _, _, s = self._centerline_from_pos(pos)
        return s

    def distance_to_boundaries(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        heading, center, _ = self._centerline_from_pos(pos)
        lane_dir = torch.stack([torch.cos(heading), torch.sin(heading)], dim=-1)
        offset_vec = pos - center
        offset = lane_dir[..., 0] * offset_vec[..., 1] - lane_dir[..., 1] * offset_vec[..., 0]
        half = self.lane_width / 2.0
        dl = half - offset
        dr = half + offset
        return dl, dr

    def length(self) -> float:
        return self._length

    def centerline_paths(self, num_points: int = 200) -> list[torch.Tensor]:
        num = max(8, int(num_points))
        seg = max(2, num // 4)
        straight = self.straight_length
        r = self.radius

        xs_bottom = torch.linspace(0.0, straight, seg)
        ys_bottom = torch.full_like(xs_bottom, -r)
        bottom = torch.stack([xs_bottom, ys_bottom], dim=-1)

        angles_right = torch.linspace(-math.pi / 2.0, math.pi / 2.0, seg)
        xr = straight + r * torch.cos(angles_right)
        yr = r * torch.sin(angles_right)
        right = torch.stack([xr, yr], dim=-1)

        xs_top = torch.linspace(straight, 0.0, seg)
        ys_top = torch.full_like(xs_top, r)
        top = torch.stack([xs_top, ys_top], dim=-1)

        angles_left = torch.linspace(math.pi / 2.0, 3.0 * math.pi / 2.0, seg)
        xl = r * torch.cos(angles_left)
        yl = r * torch.sin(angles_left)
        left = torch.stack([xl, yl], dim=-1)

        path = torch.cat([bottom, right, top, left], dim=0)
        return [path]

    def _centerline_from_s(
        self, s: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_wrapped = torch.remainder(s, self._length)
        straight_len = self.straight_length
        r = self.radius
        s1 = straight_len
        s2 = straight_len + math.pi * r
        s3 = straight_len + math.pi * r + straight_len

        heading = torch.zeros_like(s_wrapped)
        curvature = torch.zeros_like(s_wrapped)
        x = torch.zeros_like(s_wrapped)
        y = torch.zeros_like(s_wrapped)

        mask_bottom = s_wrapped < s1
        x = torch.where(mask_bottom, s_wrapped, x)
        y = torch.where(mask_bottom, torch.full_like(y, -r), y)
        heading = torch.where(mask_bottom, torch.zeros_like(heading), heading)

        mask_right = (s_wrapped >= s1) & (s_wrapped < s2)
        angle_right = (s_wrapped - s1) / r - math.pi / 2.0
        x = torch.where(mask_right, straight_len + r * torch.cos(angle_right), x)
        y = torch.where(mask_right, r * torch.sin(angle_right), y)
        heading = torch.where(mask_right, angle_right + math.pi / 2.0, heading)
        curvature = torch.where(mask_right, torch.full_like(curvature, 1.0 / r), curvature)

        mask_top = (s_wrapped >= s2) & (s_wrapped < s3)
        x_top = straight_len - (s_wrapped - s2)
        x = torch.where(mask_top, x_top, x)
        y = torch.where(mask_top, torch.full_like(y, r), y)
        heading = torch.where(mask_top, torch.full_like(heading, math.pi), heading)

        mask_left = s_wrapped >= s3
        angle_left = (s_wrapped - s3) / r + math.pi / 2.0
        x = torch.where(mask_left, r * torch.cos(angle_left), x)
        y = torch.where(mask_left, r * torch.sin(angle_left), y)
        heading = torch.where(mask_left, angle_left + math.pi / 2.0, heading)
        curvature = torch.where(mask_left, torch.full_like(curvature, 1.0 / r), curvature)

        if self.clockwise:
            heading = wrap_angle(heading + math.pi)
            curvature = -curvature

        center = torch.stack([x, y], dim=-1)
        return heading, center, curvature

    def _centerline_from_pos(
        self, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = pos[..., 0]
        y = pos[..., 1]
        straight_len = self.straight_length
        r = self.radius

        x_bottom = torch.clamp(x, 0.0, straight_len)
        y_bottom = torch.full_like(x_bottom, -r)
        dist_bottom = torch.sqrt((x - x_bottom) ** 2 + (y - y_bottom) ** 2)
        s_bottom = x_bottom
        heading_bottom = torch.zeros_like(x_bottom)

        dx_right = x - straight_len
        dy_right = y
        angle_right = torch.atan2(dy_right, dx_right)
        angle_right = torch.clamp(angle_right, -math.pi / 2.0, math.pi / 2.0)
        x_right = straight_len + r * torch.cos(angle_right)
        y_right = r * torch.sin(angle_right)
        dist_right = torch.abs(torch.sqrt(dx_right**2 + dy_right**2) - r)
        s_right = straight_len + (angle_right + math.pi / 2.0) * r
        heading_right = angle_right + math.pi / 2.0

        x_top = torch.clamp(x, 0.0, straight_len)
        y_top = torch.full_like(x_top, r)
        dist_top = torch.sqrt((x - x_top) ** 2 + (y - y_top) ** 2)
        s_top = straight_len + math.pi * r + (straight_len - x_top)
        heading_top = torch.full_like(x_top, math.pi)

        dx_left = x
        dy_left = y
        angle_left = torch.remainder(torch.atan2(dy_left, dx_left), 2.0 * math.pi)
        angle_left = torch.clamp(angle_left, math.pi / 2.0, 3.0 * math.pi / 2.0)
        x_left = r * torch.cos(angle_left)
        y_left = r * torch.sin(angle_left)
        dist_left = torch.abs(torch.sqrt(dx_left**2 + dy_left**2) - r)
        s_left = straight_len + math.pi * r + straight_len + (angle_left - math.pi / 2.0) * r
        heading_left = angle_left + math.pi / 2.0

        dist_stack = torch.stack([dist_bottom, dist_right, dist_top, dist_left], dim=-1)
        idx = torch.argmin(dist_stack, dim=-1)

        s_stack = torch.stack([s_bottom, s_right, s_top, s_left], dim=-1)
        heading_stack = torch.stack(
            [heading_bottom, heading_right, heading_top, heading_left], dim=-1
        )
        x_stack = torch.stack([x_bottom, x_right, x_top, x_left], dim=-1)
        y_stack = torch.stack([y_bottom, y_right, y_top, y_left], dim=-1)

        gather = idx.unsqueeze(-1)
        s_sel = torch.gather(s_stack, -1, gather).squeeze(-1)
        heading_sel = torch.gather(heading_stack, -1, gather).squeeze(-1)
        x_sel = torch.gather(x_stack, -1, gather).squeeze(-1)
        y_sel = torch.gather(y_stack, -1, gather).squeeze(-1)

        if self.clockwise:
            s_sel = torch.remainder(self._length - s_sel, self._length)
            heading_sel = wrap_angle(heading_sel + math.pi)

        center = torch.stack([x_sel, y_sel], dim=-1)
        return heading_sel, center, s_sel


class RoundaboutMap(BaseMap):
    name = "roundabout"
    wrap = True

    def __init__(
        self,
        radius: float = 30.0,
        lane_width: float = 7.0,
        arm_length: float = 60.0,
        arm_width: float | None = None,
        arm_lanes: int = 2,
        clockwise: bool = False,
    ) -> None:
        super().__init__(lane_width=lane_width)
        self.radius = radius
        self.arm_length = arm_length
        self.arm_lanes = max(1, int(arm_lanes))
        self.arm_width = arm_width or (lane_width * float(self.arm_lanes))
        self.clockwise = clockwise
        self._length = 2.0 * math.pi * radius

        self._merge_angles = torch.tensor([0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0])

    def sample_positions(
        self,
        batch_size: int,
        num_vehicles: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        arm_id = torch.randint(0, 4, (batch_size, num_vehicles), device=device, generator=generator)
        max_slot = max(int((self.arm_length - 7.0) // 16.0), 0)
        slot = torch.randint(
            0, max_slot + 1, (batch_size, num_vehicles), device=device, generator=generator
        )
        offset = torch.rand((batch_size, num_vehicles), device=device, generator=generator) * 7.0
        dist = torch.clamp(slot.float() * 16.0 + offset, 0.0, self.arm_length)

        pos = torch.zeros((batch_size, num_vehicles, 2), device=device)
        heading = torch.zeros((batch_size, num_vehicles), device=device)

        east = arm_id == 0
        west = arm_id == 1
        north = arm_id == 2
        south = arm_id == 3

        pos[..., 0] = torch.where(east, self.radius + dist, pos[..., 0])
        pos[..., 1] = torch.where(east, torch.zeros_like(dist), pos[..., 1])
        heading = torch.where(east, torch.full_like(heading, math.pi), heading)

        pos[..., 0] = torch.where(west, -self.radius - dist, pos[..., 0])
        pos[..., 1] = torch.where(west, torch.zeros_like(dist), pos[..., 1])
        heading = torch.where(west, torch.zeros_like(heading), heading)

        pos[..., 0] = torch.where(north, torch.zeros_like(dist), pos[..., 0])
        pos[..., 1] = torch.where(north, self.radius + dist, pos[..., 1])
        heading = torch.where(north, torch.full_like(heading, -math.pi / 2.0), heading)

        pos[..., 0] = torch.where(south, torch.zeros_like(dist), pos[..., 0])
        pos[..., 1] = torch.where(south, -self.radius - dist, pos[..., 1])
        heading = torch.where(south, torch.full_like(heading, math.pi / 2.0), heading)

        if self.arm_lanes > 1:
            lane_width = self.arm_width / float(self.arm_lanes)
            lane_idx = torch.randint(
                0,
                self.arm_lanes,
                (batch_size, num_vehicles),
                device=device,
                generator=generator,
            )
            lane_center = (-0.5 * self.arm_width) + lane_width * (lane_idx.float() + 0.5)
            lane_jitter = (
                torch.rand((batch_size, num_vehicles), device=device, generator=generator) - 0.5
            ) * (lane_width * 0.6)
            lateral = lane_center + lane_jitter
        else:
            lateral = torch.rand((batch_size, num_vehicles), device=device, generator=generator) * (
                self.arm_width * 0.8
            ) - (self.arm_width * 0.4)
        normal = torch.stack([-torch.sin(heading), torch.cos(heading)], dim=-1)
        pos = pos + normal * lateral.unsqueeze(-1)
        heading = self.lane_heading(pos)
        heading = (
            heading
            + torch.randn((batch_size, num_vehicles), device=device, generator=generator) * 0.05
        )

        return pos, heading

    def lane_direction(self, pos: torch.Tensor) -> torch.Tensor:
        heading, _, _, _ = self._centerline_from_pos(pos)
        return unit_vector(torch.stack([torch.cos(heading), torch.sin(heading)], dim=-1))

    def lane_heading_at_s(
        self, s: torch.Tensor, segment_id: torch.Tensor | None = None
    ) -> torch.Tensor:
        if segment_id is None:
            segment_id = torch.zeros_like(s, dtype=torch.long)
        heading = torch.zeros_like(s)
        ring = segment_id == 0
        angle = s / self.radius
        heading = torch.where(ring, angle + math.pi / 2.0, heading)

        heading = torch.where(segment_id == 1, torch.full_like(heading, math.pi), heading)
        heading = torch.where(segment_id == 2, torch.full_like(heading, -math.pi / 2.0), heading)
        heading = torch.where(segment_id == 3, torch.full_like(heading, 0.0), heading)
        heading = torch.where(segment_id == 4, torch.full_like(heading, math.pi / 2.0), heading)

        if self.clockwise:
            heading = wrap_angle(heading + math.pi)
        return heading

    def curvature_at_s(
        self, s: torch.Tensor, segment_id: torch.Tensor | None = None
    ) -> torch.Tensor:
        if segment_id is None:
            segment_id = torch.zeros_like(s, dtype=torch.long)
        curvature = torch.zeros_like(s)
        ring = segment_id == 0
        curvature = torch.where(ring, torch.full_like(curvature, 1.0 / self.radius), curvature)
        if self.clockwise:
            curvature = torch.where(ring, -curvature, curvature)
        return curvature

    def s_coordinate(self, pos: torch.Tensor) -> torch.Tensor:
        _, _, s, _ = self._centerline_from_pos(pos)
        return s

    def distance_to_boundaries(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        heading, center, _, segment = self._centerline_from_pos(pos, return_segment=True)
        lane_dir = torch.stack([torch.cos(heading), torch.sin(heading)], dim=-1)
        offset_vec = pos - center
        offset = lane_dir[..., 0] * offset_vec[..., 1] - lane_dir[..., 1] * offset_vec[..., 0]
        half_ring = self.lane_width / 2.0
        arm_lane_half = (self.arm_width / float(self.arm_lanes)) / 2.0
        half = torch.where(
            segment == 0,
            torch.full_like(offset, half_ring),
            torch.full_like(offset, arm_lane_half),
        )
        dl = half - offset
        dr = half + offset
        return dl, dr

    def length(self) -> float:
        return self._length

    def centerline_paths(self, num_points: int = 200) -> list[torch.Tensor]:
        num = max(8, int(num_points))
        angles = torch.linspace(0.0, 2.0 * math.pi, num)
        ring = torch.stack(
            [self.radius * torch.cos(angles), self.radius * torch.sin(angles)], dim=-1
        )

        arm_points = max(2, num // 8)
        arm = torch.linspace(0.0, self.arm_length, arm_points)
        east = torch.stack([self.radius + arm, torch.zeros_like(arm)], dim=-1)
        west = torch.stack([-self.radius - arm, torch.zeros_like(arm)], dim=-1)
        north = torch.stack([torch.zeros_like(arm), self.radius + arm], dim=-1)
        south = torch.stack([torch.zeros_like(arm), -self.radius - arm], dim=-1)
        return [ring, east, west, north, south]

    def segment_id(self, pos: torch.Tensor) -> torch.Tensor:
        _, _, _, segment = self._centerline_from_pos(pos, return_segment=True)
        return segment

    def wrap_mask(self, segment_id: torch.Tensor) -> torch.Tensor:
        return segment_id == 0

    def merge_s(self, segment_id: torch.Tensor) -> torch.Tensor:
        merge_s = torch.zeros_like(segment_id, dtype=torch.float)
        for idx, angle in enumerate(self._merge_angles.tolist(), start=1):
            merge_s = torch.where(
                segment_id == idx, torch.full_like(merge_s, angle * self.radius), merge_s
            )
        return merge_s

    def closest_conflicting(
        self, state: VehicleState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        segment_id = self.segment_id(state.pos)
        ring = segment_id == 0
        lane_dir = self.lane_direction(state.pos)
        to_center = -state.pos
        inbound = (lane_dir * to_center).sum(dim=-1) > 0
        entry = (segment_id != 0) & inbound

        s_coord = self.s_coordinate(state.pos)
        merge_s = self.merge_s(segment_id)

        ring_s = s_coord
        ring_speed = state.speed

        merge_s_i = merge_s.unsqueeze(-1)
        ring_s_j = ring_s.unsqueeze(-2)
        ring_dist = torch.remainder(merge_s_i - ring_s_j, self._length)

        ring_mask_j = ring.unsqueeze(-2)
        entry_mask_i = entry.unsqueeze(-1)
        ring_dist = torch.where(
            ring_mask_j & entry_mask_i, ring_dist, torch.full_like(ring_dist, float("inf"))
        )

        d_ccv, idx = torch.min(ring_dist, dim=-1)
        idx = idx.to(torch.long)
        speed_ccv = torch.gather(ring_speed, 1, idx)
        t_ccv = d_ccv / torch.clamp(speed_ccv, min=1e-3)

        d_ccv = torch.where(entry, d_ccv, torch.full_like(d_ccv, float("inf")))
        t_ccv = torch.where(entry, t_ccv, torch.full_like(t_ccv, float("inf")))
        return d_ccv, t_ccv, entry

    def _centerline_from_pos(
        self, pos: torch.Tensor, return_segment: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        x = pos[..., 0]
        y = pos[..., 1]

        r = torch.sqrt(x**2 + y**2)
        dist_ring = torch.abs(r - self.radius)

        arm_lane_width = self.arm_width / float(self.arm_lanes)
        half_arm = self.arm_width / 2.0
        lane_idx_y = torch.floor((y + half_arm) / arm_lane_width).clamp(0, self.arm_lanes - 1)
        lane_center_y = -half_arm + arm_lane_width * (lane_idx_y + 0.5)
        lane_idx_x = torch.floor((x + half_arm) / arm_lane_width).clamp(0, self.arm_lanes - 1)
        lane_center_x = -half_arm + arm_lane_width * (lane_idx_x + 0.5)

        x_east = torch.clamp(x, self.radius, self.radius + self.arm_length)
        dist_east = torch.sqrt((x - x_east) ** 2 + (y - lane_center_y) ** 2)
        inbound_east = lane_center_y >= 0
        s_east_in = self.radius + self.arm_length - x_east
        s_east_out = x_east - self.radius
        s_east = torch.where(inbound_east, s_east_in, s_east_out)
        heading_east = torch.where(inbound_east, torch.full_like(x, math.pi), torch.zeros_like(x))

        x_west = torch.clamp(x, -self.radius - self.arm_length, -self.radius)
        dist_west = torch.sqrt((x - x_west) ** 2 + (y - lane_center_y) ** 2)
        inbound_west = lane_center_y <= 0
        s_west_in = x_west + self.radius + self.arm_length
        s_west_out = -self.radius - x_west
        s_west = torch.where(inbound_west, s_west_in, s_west_out)
        heading_west = torch.where(inbound_west, torch.zeros_like(x), torch.full_like(x, math.pi))

        y_north = torch.clamp(y, self.radius, self.radius + self.arm_length)
        dist_north = torch.sqrt((x - lane_center_x) ** 2 + (y - y_north) ** 2)
        inbound_north = lane_center_x <= 0
        s_north_in = self.radius + self.arm_length - y_north
        s_north_out = y_north - self.radius
        s_north = torch.where(inbound_north, s_north_in, s_north_out)
        heading_north = torch.where(
            inbound_north, torch.full_like(x, -math.pi / 2.0), torch.full_like(x, math.pi / 2.0)
        )

        y_south = torch.clamp(y, -self.radius - self.arm_length, -self.radius)
        dist_south = torch.sqrt((x - lane_center_x) ** 2 + (y - y_south) ** 2)
        inbound_south = lane_center_x >= 0
        s_south_in = y_south + self.radius + self.arm_length
        s_south_out = -self.radius - y_south
        s_south = torch.where(inbound_south, s_south_in, s_south_out)
        heading_south = torch.where(
            inbound_south, torch.full_like(x, math.pi / 2.0), torch.full_like(x, -math.pi / 2.0)
        )

        dist_stack = torch.stack([dist_ring, dist_east, dist_north, dist_west, dist_south], dim=-1)
        idx = torch.argmin(dist_stack, dim=-1)

        angle = torch.remainder(torch.atan2(y, x), 2.0 * math.pi)
        s_ring = angle * self.radius
        heading_ring = angle + math.pi / 2.0

        s_stack = torch.stack([s_ring, s_east, s_north, s_west, s_south], dim=-1)
        heading_stack = torch.stack(
            [heading_ring, heading_east, heading_north, heading_west, heading_south], dim=-1
        )

        x_ring = self.radius * torch.cos(angle)
        y_ring = self.radius * torch.sin(angle)
        x_stack = torch.stack([x_ring, x_east, lane_center_x, x_west, lane_center_x], dim=-1)
        y_stack = torch.stack([y_ring, lane_center_y, y_north, lane_center_y, y_south], dim=-1)

        gather = idx.unsqueeze(-1)
        s_sel = torch.gather(s_stack, -1, gather).squeeze(-1)
        heading_sel = torch.gather(heading_stack, -1, gather).squeeze(-1)
        x_sel = torch.gather(x_stack, -1, gather).squeeze(-1)
        y_sel = torch.gather(y_stack, -1, gather).squeeze(-1)

        if self.clockwise:
            heading_sel = wrap_angle(heading_sel + math.pi)
            s_sel = torch.where(
                idx == 0, torch.remainder(self._length - s_sel, self._length), s_sel
            )

        center = torch.stack([x_sel, y_sel], dim=-1)
        if return_segment:
            return heading_sel, center, s_sel, idx
        return heading_sel, center, s_sel, None
