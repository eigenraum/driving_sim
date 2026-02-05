from __future__ import annotations

import math

import pygame

from ppo_driving.core.maps import BaseMap, CircleMap, StraightMap
from ppo_driving.core.state import VehicleState


class PygameRenderer:
    def __init__(
        self,
        road_map: BaseMap,
        window_size: tuple[int, int] = (900, 900),
        fps: int = 30,
    ) -> None:
        pygame.init()
        self.road_map = road_map
        self.window_size = window_size
        self.fps = fps
        self.screen = pygame.display.set_mode(window_size)
        pygame.display.set_caption("PPO Driving Simulator")
        self.clock = pygame.time.Clock()
        self.closed = False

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
        else:
            center = (0.0, 0.0)
            scale = min(w, h) / 100.0
        return center, scale

    def close(self) -> None:
        pygame.quit()
        self.closed = True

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
        else:
            pass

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

    def render(self, state: VehicleState, info_text: str | None = None) -> bool:
        if self.closed:
            return False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return False

        self._draw_map()
        # Render first scenario
        pos = state.pos[0].detach().cpu()
        heading = state.heading[0].detach().cpu()
        length = state.length[0].detach().cpu()
        width = state.width[0].detach().cpu()
        active = state.active[0].detach().cpu()

        for i in range(pos.shape[0]):
            if not bool(active[i]):
                continue
            self._draw_vehicle(
                float(pos[i, 0]),
                float(pos[i, 1]),
                float(heading[i]),
                float(length[i]),
                float(width[i]),
                color=(0, 180, 255),
            )

        if info_text:
            text_surface = self.font.render(info_text, True, (230, 230, 230))
            self.screen.blit(text_surface, (10, 10))

        pygame.display.flip()
        self.clock.tick(self.fps)
        return True
