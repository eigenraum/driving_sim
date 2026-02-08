from __future__ import annotations

import math

import torch

from ppo_driving.core.maps import BaseMap, CircleMap, OvalMap, RoundaboutMap, StraightMap
from ppo_driving.core.state import VehicleState


class TextRenderer:
    def __init__(
        self,
        road_map: BaseMap,
        width: int = 80,
        height: int = 40,
        boundary_eps: float = 0.6,
        show_centerline: bool = False,
        centerline_eps: float = 0.25,
        follow_actor: int | None = None,
        follow_margin: float = 20.0,
        show_axes: bool = False,
        show_ids: bool = False,
        show_grid: bool = False,
        grid_step: int = 5,
        grid_char: str = ",",
        highlight_collision: bool = True,
        highlight_offroad: bool = True,
    ) -> None:
        self.road_map = road_map
        self.width = max(10, int(width))
        self.height = max(10, int(height))
        self.boundary_eps = boundary_eps
        self.show_centerline = show_centerline
        self.centerline_eps = centerline_eps
        self.follow_actor = follow_actor
        self.follow_margin = float(follow_margin)
        self.show_axes = show_axes
        self.show_ids = show_ids
        self.show_grid = show_grid
        self.grid_step = max(1, int(grid_step))
        self.grid_char = grid_char[:1] if grid_char else ","
        self.highlight_collision = highlight_collision
        self.highlight_offroad = highlight_offroad
        self.bounds = self._infer_bounds()

    def _infer_bounds(self) -> tuple[float, float, float, float]:
        if isinstance(self.road_map, StraightMap):
            half = self.road_map.lane_width * 1.5
            min_x = -self.road_map.lane_width * 0.5
            max_x = self.road_map.length() + self.road_map.lane_width * 0.5
            return min_x, max_x, -half, half
        if isinstance(self.road_map, CircleMap):
            extent = self.road_map.radius + self.road_map.lane_width
            return -extent, extent, -extent, extent
        if isinstance(self.road_map, OvalMap):
            radius = self.road_map.radius + self.road_map.lane_width
            min_x = -radius
            max_x = self.road_map.straight_length + radius
            return min_x, max_x, -radius, radius
        if isinstance(self.road_map, RoundaboutMap):
            extent = self.road_map.radius + self.road_map.arm_length + self.road_map.arm_width / 2.0
            return -extent, extent, -extent, extent
        return -50.0, 50.0, -50.0, 50.0

    def _heading_glyph(self, heading: float) -> str:
        angle = heading % (2.0 * math.pi)
        if angle < math.pi / 4.0 or angle >= 7.0 * math.pi / 4.0:
            return ">"
        if angle < 3.0 * math.pi / 4.0:
            return "^"
        if angle < 5.0 * math.pi / 4.0:
            return "<"
        return "v"

    def _bounds_for_state(
        self, state: VehicleState, actor: int | None
    ) -> tuple[float, float, float, float]:
        if actor is None:
            return self.bounds
        if state.pos.ndim != 3:
            return self.bounds
        if actor < 0 or actor >= state.pos.shape[1]:
            return self.bounds
        active = state.active[0, actor].detach().cpu()
        if not bool(active):
            return self.bounds
        pos = state.pos[0, actor].detach().cpu()
        margin = max(self.follow_margin, 1.0)
        x = float(pos[0])
        y = float(pos[1])
        return x - margin, x + margin, y - margin, y + margin

    def bounds_for_state(
        self, state: VehicleState, actor: int | None
    ) -> tuple[float, float, float, float]:
        return self._bounds_for_state(state, actor)

    def legend(self) -> str:
        parts = ["legend:", ".=road", "#=boundary", "A=actor", "X=collision", "!=offroad"]
        if self.show_centerline:
            parts.append(":=centerline")
        if self.show_ids:
            parts.append("0-9=ids")
        if self.show_axes:
            parts.append("|/-=axes")
        if self.show_grid:
            parts.append(f"{self.grid_char}=grid")
        return " ".join(parts)

    def render(
        self,
        state: VehicleState,
        actor: int | None = None,
        clear: bool = True,
        header: str | None = None,
        collision_mask: torch.Tensor | None = None,
        offroad_mask: torch.Tensor | None = None,
    ) -> str:
        actor_focus = self.follow_actor if self.follow_actor is not None else actor
        actor_highlight = actor if actor is not None else self.follow_actor
        min_x, max_x, min_y, max_y = self._bounds_for_state(state, actor_focus)
        xs = torch.linspace(min_x, max_x, self.width)
        ys = torch.linspace(max_y, min_y, self.height)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        pos = torch.stack([grid_x, grid_y], dim=-1)

        dl, dr = self.road_map.distance_to_boundaries(pos)
        on_road = (dl >= 0.0) & (dr >= 0.0)
        boundary = on_road & ((dl.abs() < self.boundary_eps) | (dr.abs() < self.boundary_eps))
        if self.show_centerline:
            offset = 0.5 * (dr - dl)
            centerline = on_road & (offset.abs() < self.centerline_eps)
        else:
            centerline = torch.zeros_like(on_road)

        grid = [[" " for _ in range(self.width)] for _ in range(self.height)]
        on_road_list = on_road.tolist()
        boundary_list = boundary.tolist()
        centerline_list = centerline.tolist()
        for r in range(self.height):
            for c in range(self.width):
                if on_road_list[r][c]:
                    grid[r][c] = "."
                if boundary_list[r][c]:
                    grid[r][c] = "#"
                if centerline_list[r][c] and grid[r][c] == ".":
                    grid[r][c] = ":"

        if self.show_grid:
            for r in range(0, self.height, self.grid_step):
                for c in range(self.width):
                    if grid[r][c] == " ":
                        grid[r][c] = self.grid_char
            for c in range(0, self.width, self.grid_step):
                for r in range(self.height):
                    if grid[r][c] == " ":
                        grid[r][c] = self.grid_char

        if self.show_axes:
            col0 = None
            row0 = None
            if min_x <= 0.0 <= max_x:
                col0 = int((0.0 - min_x) / (max_x - min_x) * (self.width - 1))
                col0 = max(0, min(self.width - 1, col0))
                for r in range(self.height):
                    grid[r][col0] = "|"
            if min_y <= 0.0 <= max_y:
                row0 = int((max_y - 0.0) / (max_y - min_y) * (self.height - 1))
                row0 = max(0, min(self.height - 1, row0))
                for c in range(self.width):
                    grid[row0][c] = "-"
            if row0 is not None and col0 is not None:
                grid[row0][col0] = "+"

        pos_state = state.pos[0].detach().cpu()
        heading_state = state.heading[0].detach().cpu()
        active = state.active[0].detach().cpu()
        collision_list = None
        if collision_mask is not None:
            collision_list = collision_mask[0].detach().cpu().bool().tolist()
        offroad_list = None
        if offroad_mask is not None:
            offroad_list = offroad_mask[0].detach().cpu().bool().tolist()

        for i in range(pos_state.shape[0]):
            if not bool(active[i]):
                continue
            x = float(pos_state[i, 0])
            y = float(pos_state[i, 1])
            col = int((x - min_x) / (max_x - min_x) * (self.width - 1))
            row = int((max_y - y) / (max_y - min_y) * (self.height - 1))
            col = max(0, min(self.width - 1, col))
            row = max(0, min(self.height - 1, row))
            if actor_highlight is not None and i == actor_highlight:
                glyph = "A"
            elif self.show_ids:
                glyph = str(i % 10)
            else:
                glyph = self._heading_glyph(float(heading_state[i]))
            if self.highlight_offroad and offroad_list is not None and offroad_list[i]:
                glyph = "!"
            if self.highlight_collision and collision_list is not None and collision_list[i]:
                glyph = "X"
            grid[row][col] = glyph

        lines = ["".join(row) for row in grid]
        if header:
            header_lines = header.splitlines()
            lines = header_lines + lines
        text = "\n".join(lines)
        if clear:
            text = "\x1b[2J\x1b[H" + text
        return text
