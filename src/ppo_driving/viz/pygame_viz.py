from __future__ import annotations

import math

import pygame
import torch

from ppo_driving.core.config import RayObservationConfig
from ppo_driving.core.maps import BaseMap, CircleMap, OvalMap, RoundaboutMap, StraightMap
from ppo_driving.core.state import VehicleState


class PygameRenderer:
    def __init__(
        self,
        road_map: BaseMap,
        window_size: tuple[int, int] = (900, 900),
        fps: int = 30,
        show_observation: bool = False,
        obs_actor: int | None = None,
        ray_config: RayObservationConfig | None = None,
        show_axes: bool = False,
        show_ids: bool = False,
        show_trails: bool = False,
        trail_length: int = 60,
        trail_actor: int | None = None,
        trail_all: bool = False,
        follow_actor: int | None = None,
        zoom: float = 1.0,
        show_velocity: bool = False,
        velocity_scale: float = 0.5,
        show_inactive: bool = False,
        highlight_collision: bool = True,
        highlight_offroad: bool = True,
        show_centerline: bool = False,
        centerline_samples: int = 200,
        highlight_actor: int | None = None,
    ) -> None:
        pygame.init()
        self.road_map = road_map
        self.window_size = window_size
        self.fps = fps
        self.screen = pygame.display.set_mode(window_size)
        pygame.display.set_caption("PPO Driving Simulator")
        self.clock = pygame.time.Clock()
        self.closed = False
        self.show_observation = show_observation
        self.obs_actor = obs_actor
        self.ray_config = ray_config
        self.show_axes = show_axes
        self.show_ids = show_ids
        self.show_trails = show_trails
        self.trail_length = max(1, int(trail_length))
        self.trail_actor = trail_actor
        self.trail_all = trail_all
        self.follow_actor = follow_actor
        self.zoom = float(zoom)
        self.show_velocity = show_velocity
        self.velocity_scale = float(velocity_scale)
        self.show_inactive = show_inactive
        self.highlight_collision = highlight_collision
        self.highlight_offroad = highlight_offroad
        self.show_centerline = show_centerline
        self.centerline_samples = max(10, int(centerline_samples))
        self.highlight_actor = highlight_actor
        self._trail_history: dict[int, list[tuple[float, float]]] = {}

        self.center, self.scale = self._infer_view()
        self.font = pygame.font.SysFont("Arial", 14)

    def _infer_view(self) -> tuple[tuple[float, float], float]:
        w, h = self.window_size
        if isinstance(self.road_map, StraightMap):
            center = (self.road_map.length() / 2.0, 0.0)
            scale = min(w / (self.road_map.length() * 1.1), h / (self.road_map.lane_width * 6.0))
        elif isinstance(self.road_map, CircleMap):
            radius = self.road_map.radius + self.road_map.lane_width
            center = (0.0, 0.0)
            scale = min(w, h) / (2.4 * radius)
        elif isinstance(self.road_map, OvalMap):
            radius = self.road_map.radius + self.road_map.lane_width / 2.0
            straight = self.road_map.straight_length
            center = (straight / 2.0, 0.0)
            width = straight + 2.0 * radius
            height = 2.0 * radius
            scale = min(w / (width * 1.1), h / (height * 1.3))
        elif isinstance(self.road_map, RoundaboutMap):
            half_width = max(self.road_map.arm_width, self.road_map.lane_width) / 2.0
            extent = self.road_map.radius + self.road_map.arm_length + half_width
            center = (0.0, 0.0)
            scale = min(w, h) / (2.4 * extent)
        else:
            center = (0.0, 0.0)
            scale = min(w, h) / 100.0
        return center, scale * self.zoom

    def _update_follow_center(self, state: VehicleState) -> None:
        if self.follow_actor is None:
            return
        if state.pos.ndim != 3:
            return
        actor = self.follow_actor
        if actor < 0 or actor >= state.pos.shape[1]:
            return
        if not bool(state.active[0, actor].detach().cpu()):
            return
        pos = state.pos[0, actor].detach().cpu()
        self.center = (float(pos[0]), float(pos[1]))

    def close(self) -> None:
        pygame.quit()
        self.closed = True

    def save_frame(self, path: str) -> None:
        pygame.image.save(self.screen, path)

    def world_to_screen(self, x: float, y: float) -> tuple[int, int]:
        cx, cy = self.center
        sx = (x - cx) * self.scale + (self.window_size[0] / 2.0)
        sy = (self.window_size[1] / 2.0) - (y - cy) * self.scale
        return int(sx), int(sy)

    def _draw_map(self) -> None:
        self.screen.fill((20, 20, 20))
        if isinstance(self.road_map, StraightMap):
            half = self.road_map.lane_width / 2.0
            x0, y0 = self.world_to_screen(0.0, -half)
            x1, y1 = self.world_to_screen(self.road_map.length(), -half)
            x2, y2 = self.world_to_screen(0.0, half)
            x3, y3 = self.world_to_screen(self.road_map.length(), half)
            pygame.draw.line(self.screen, (200, 200, 200), (x0, y0), (x1, y1), 2)
            pygame.draw.line(self.screen, (200, 200, 200), (x2, y2), (x3, y3), 2)
            pygame.draw.line(
                self.screen,
                (80, 80, 80),
                self.world_to_screen(0.0, 0.0),
                self.world_to_screen(self.road_map.length(), 0.0),
                1,
            )
        elif isinstance(self.road_map, CircleMap):
            center = self.world_to_screen(0.0, 0.0)
            outer = int((self.road_map.radius + self.road_map.lane_width / 2.0) * self.scale)
            inner = int((self.road_map.radius - self.road_map.lane_width / 2.0) * self.scale)
            pygame.draw.circle(self.screen, (200, 200, 200), center, outer, 2)
            pygame.draw.circle(self.screen, (200, 200, 200), center, inner, 2)
        elif isinstance(self.road_map, OvalMap):
            lane_half = self.road_map.lane_width / 2.0
            r_outer = self.road_map.radius + lane_half
            r_inner = max(self.road_map.radius - lane_half, 0.0)
            straight = self.road_map.straight_length

            for radius in (r_outer, r_inner):
                # Bottom straight
                x0, y0 = self.world_to_screen(0.0, -radius)
                x1, y1 = self.world_to_screen(straight, -radius)
                pygame.draw.line(self.screen, (200, 200, 200), (x0, y0), (x1, y1), 2)
                # Top straight
                x2, y2 = self.world_to_screen(0.0, radius)
                x3, y3 = self.world_to_screen(straight, radius)
                pygame.draw.line(self.screen, (200, 200, 200), (x2, y2), (x3, y3), 2)

                # Right arc
                right_center = (straight, 0.0)
                rect_right = pygame.Rect(0, 0, 0, 0)
                rect_right.width = int(2 * radius * self.scale)
                rect_right.height = int(2 * radius * self.scale)
                rect_right.center = self.world_to_screen(*right_center)
                pygame.draw.arc(
                    self.screen,
                    (200, 200, 200),
                    rect_right,
                    -math.pi / 2.0,
                    math.pi / 2.0,
                    2,
                )

                # Left arc
                left_center = (0.0, 0.0)
                rect_left = pygame.Rect(0, 0, 0, 0)
                rect_left.width = int(2 * radius * self.scale)
                rect_left.height = int(2 * radius * self.scale)
                rect_left.center = self.world_to_screen(*left_center)
                pygame.draw.arc(
                    self.screen,
                    (200, 200, 200),
                    rect_left,
                    math.pi / 2.0,
                    3.0 * math.pi / 2.0,
                    2,
                )
        elif isinstance(self.road_map, RoundaboutMap):
            lane_half = self.road_map.lane_width / 2.0
            outer = self.road_map.radius + lane_half
            inner = max(self.road_map.radius - lane_half, 0.0)
            center = self.world_to_screen(0.0, 0.0)
            pygame.draw.circle(self.screen, (200, 200, 200), center, int(outer * self.scale), 2)
            pygame.draw.circle(self.screen, (200, 200, 200), center, int(inner * self.scale), 2)

            arm_half = self.road_map.arm_width / 2.0
            r = self.road_map.radius
            arm = self.road_map.arm_length
            color = (200, 200, 200)

            # East arm
            pygame.draw.line(
                self.screen,
                color,
                self.world_to_screen(r, -arm_half),
                self.world_to_screen(r + arm, -arm_half),
                2,
            )
            pygame.draw.line(
                self.screen,
                color,
                self.world_to_screen(r, arm_half),
                self.world_to_screen(r + arm, arm_half),
                2,
            )
            # West arm
            pygame.draw.line(
                self.screen,
                color,
                self.world_to_screen(-r, -arm_half),
                self.world_to_screen(-r - arm, -arm_half),
                2,
            )
            pygame.draw.line(
                self.screen,
                color,
                self.world_to_screen(-r, arm_half),
                self.world_to_screen(-r - arm, arm_half),
                2,
            )
            # North arm
            pygame.draw.line(
                self.screen,
                color,
                self.world_to_screen(-arm_half, r),
                self.world_to_screen(-arm_half, r + arm),
                2,
            )
            pygame.draw.line(
                self.screen,
                color,
                self.world_to_screen(arm_half, r),
                self.world_to_screen(arm_half, r + arm),
                2,
            )
            # South arm
            pygame.draw.line(
                self.screen,
                color,
                self.world_to_screen(-arm_half, -r),
                self.world_to_screen(-arm_half, -r - arm),
                2,
            )
            pygame.draw.line(
                self.screen,
                color,
                self.world_to_screen(arm_half, -r),
                self.world_to_screen(arm_half, -r - arm),
                2,
            )
            if self.road_map.arm_width > self.road_map.lane_width * 1.2:
                divider = (80, 80, 80)
                pygame.draw.line(
                    self.screen,
                    divider,
                    self.world_to_screen(r, 0.0),
                    self.world_to_screen(r + arm, 0.0),
                    1,
                )
                pygame.draw.line(
                    self.screen,
                    divider,
                    self.world_to_screen(-r, 0.0),
                    self.world_to_screen(-r - arm, 0.0),
                    1,
                )
                pygame.draw.line(
                    self.screen,
                    divider,
                    self.world_to_screen(0.0, r),
                    self.world_to_screen(0.0, r + arm),
                    1,
                )
                pygame.draw.line(
                    self.screen,
                    divider,
                    self.world_to_screen(0.0, -r),
                    self.world_to_screen(0.0, -r - arm),
                    1,
                )
        else:
            pass
        if self.show_centerline:
            self._draw_centerline()
        if self.show_axes:
            axis_color = (80, 80, 80)
            extent = 1e3
            pygame.draw.line(
                self.screen,
                axis_color,
                self.world_to_screen(-extent, 0.0),
                self.world_to_screen(extent, 0.0),
                1,
            )
            pygame.draw.line(
                self.screen,
                axis_color,
                self.world_to_screen(0.0, -extent),
                self.world_to_screen(0.0, extent),
                1,
            )

    def _draw_centerline(self) -> None:
        color = (120, 180, 120)
        for path in self.road_map.centerline_paths(self.centerline_samples):
            if path.numel() == 0:
                continue
            points = [self.world_to_screen(float(x), float(y)) for x, y in path.tolist()]
            if len(points) >= 2:
                pygame.draw.lines(self.screen, color, False, points, 1)

    def _draw_vehicle(
        self,
        x: float,
        y: float,
        heading: float,
        length: float,
        width: float,
        color: tuple[int, int, int],
    ) -> None:
        half_l = length / 2.0
        half_w = width / 2.0
        corners = [
            (half_l, half_w),
            (half_l, -half_w),
            (-half_l, -half_w),
            (-half_l, half_w),
        ]
        cos_h = math.cos(heading)
        sin_h = math.sin(heading)
        points = []
        for cx, cy in corners:
            rx = cx * cos_h - cy * sin_h
            ry = cx * sin_h + cy * cos_h
            sx, sy = self.world_to_screen(x + rx, y + ry)
            points.append((sx, sy))
        pygame.draw.polygon(self.screen, color, points)
        # heading indicator
        fx = x + math.cos(heading) * half_l
        fy = y + math.sin(heading) * half_l
        pygame.draw.line(
            self.screen,
            (255, 255, 255),
            self.world_to_screen(x, y),
            self.world_to_screen(fx, fy),
            2,
        )

    def render(
        self,
        state: VehicleState,
        info_text: str | None = None,
        obs: torch.Tensor | None = None,
        collision_mask: torch.Tensor | None = None,
        offroad_mask: torch.Tensor | None = None,
    ) -> bool:
        if self.closed:
            return False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return False

        self._update_follow_center(state)
        self._draw_map()
        # Render first scenario
        pos = state.pos[0].detach().cpu()
        heading = state.heading[0].detach().cpu()
        speed = state.speed[0].detach().cpu()
        length = state.length[0].detach().cpu()
        width = state.width[0].detach().cpu()
        active = state.active[0].detach().cpu()
        collision = None
        if collision_mask is not None:
            collision = collision_mask[0].detach().cpu().bool().tolist()
        offroad = None
        if offroad_mask is not None:
            offroad = offroad_mask[0].detach().cpu().bool().tolist()

        if self.show_trails:
            if self.trail_all:
                indices = [i for i in range(pos.shape[0]) if bool(active[i])]
            else:
                trail_actor = self.trail_actor
                if trail_actor is None:
                    trail_actor = self.obs_actor if self.obs_actor is not None else 0
                if trail_actor is None or not (0 <= trail_actor < pos.shape[0]):
                    indices = []
                else:
                    indices = [trail_actor]
                history = self._trail_history.get(trail_actor, [])
                if indices:
                    self._trail_history = {trail_actor: history}
                else:
                    self._trail_history = {}
            for i in indices:
                if not bool(active[i]):
                    continue
                history = self._trail_history.setdefault(i, [])
                history.append((float(pos[i, 0]), float(pos[i, 1])))
                if len(history) > self.trail_length:
                    history.pop(0)
            for _idx, history in self._trail_history.items():
                if len(history) < 2:
                    continue
                color = (80, 120, 200) if self.trail_all else (255, 200, 0)
                points = [self.world_to_screen(x, y) for x, y in history]
                pygame.draw.lines(self.screen, color, False, points, 2)

        for i in range(pos.shape[0]):
            if not bool(active[i]) and not self.show_inactive:
                continue
            color = (0, 180, 255) if bool(active[i]) else (80, 80, 80)
            if self.highlight_actor is not None and i == self.highlight_actor:
                color = (240, 240, 0)
            if self.highlight_offroad and offroad is not None and offroad[i]:
                color = (255, 165, 0)
            if self.highlight_collision and collision is not None and collision[i]:
                color = (255, 80, 80)
            self._draw_vehicle(
                float(pos[i, 0]),
                float(pos[i, 1]),
                float(heading[i]),
                float(length[i]),
                float(width[i]),
                color=color,
            )
            if self.show_velocity:
                vx = math.cos(float(heading[i])) * float(speed[i]) * self.velocity_scale
                vy = math.sin(float(heading[i])) * float(speed[i]) * self.velocity_scale
                start = self.world_to_screen(float(pos[i, 0]), float(pos[i, 1]))
                end = self.world_to_screen(float(pos[i, 0]) + vx, float(pos[i, 1]) + vy)
                pygame.draw.line(self.screen, (120, 220, 120), start, end, 2)
            if self.show_ids:
                sx, sy = self.world_to_screen(float(pos[i, 0]), float(pos[i, 1]))
                label = self.font.render(str(i), True, (240, 240, 240))
                self.screen.blit(label, (sx + 4, sy + 4))

        if self.show_observation and obs is not None:
            self._draw_observation(state, obs)

        if info_text:
            text_surface = self.font.render(info_text, True, (230, 230, 230))
            self.screen.blit(text_surface, (10, 10))

        pygame.display.flip()
        self.clock.tick(self.fps)
        return True

    def _draw_observation(self, state: VehicleState, obs: torch.Tensor) -> None:
        if self.obs_actor is None:
            return
        if self.ray_config is None:
            return
        if obs.ndim != 3:
            return

        actor = self.obs_actor
        pos = state.pos[0, actor].detach().cpu()
        heading = float(state.heading[0, actor].detach().cpu())
        if not bool(state.active[0, actor].detach().cpu()):
            return

        num_rays = self.ray_config.num_rays
        if obs.shape[-1] < num_rays * 2:
            return

        distances = obs[0, actor].detach().cpu()
        vehicle_hits = distances[:num_rays]
        boundary_hits = distances[num_rays : num_rays * 2]

        if self.ray_config.normalize:
            vehicle_hits = vehicle_hits * self.ray_config.max_range
            boundary_hits = boundary_hits * self.ray_config.max_range

        angles = torch.linspace(-self.ray_config.fov / 2.0, self.ray_config.fov / 2.0, num_rays)

        origin = self.world_to_screen(float(pos[0]), float(pos[1]))
        for i in range(num_rays):
            angle = heading + float(angles[i])
            dx = math.cos(angle)
            dy = math.sin(angle)

            v_dist = float(vehicle_hits[i])
            b_dist = float(boundary_hits[i])

            hit_dist = min(v_dist, b_dist)
            hx = float(pos[0]) + dx * hit_dist
            hy = float(pos[1]) + dy * hit_dist

            pygame.draw.line(
                self.screen,
                (200, 200, 200),
                origin,
                self.world_to_screen(hx, hy),
                1,
            )

            if v_dist < b_dist:
                vx = float(pos[0]) + dx * v_dist
                vy = float(pos[1]) + dy * v_dist
                pygame.draw.line(
                    self.screen,
                    (255, 80, 80),
                    origin,
                    self.world_to_screen(vx, vy),
                    2,
                )
