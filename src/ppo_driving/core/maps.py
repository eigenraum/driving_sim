from __future__ import annotations

import math

import torch

from .utils import unit_vector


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

    def lane_heading_at_s(self, s: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def curvature_at_s(self, s: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def s_coordinate(self, pos: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def distance_to_boundaries(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def length(self) -> float:
        raise NotImplementedError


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

    def lane_heading_at_s(self, s: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(s)

    def curvature_at_s(self, s: torch.Tensor) -> torch.Tensor:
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

    def lane_heading_at_s(self, s: torch.Tensor) -> torch.Tensor:
        angle = s / self.radius
        heading = angle - (math.pi / 2.0) if self.clockwise else angle + (math.pi / 2.0)
        return heading

    def curvature_at_s(self, s: torch.Tensor) -> torch.Tensor:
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
