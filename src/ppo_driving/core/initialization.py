from __future__ import annotations

import torch

from .config import SimulationConfig
from .maps import BaseMap
from .state import VehicleState


def random_state(
    config: SimulationConfig,
    road_map: BaseMap,
    device: torch.device,
    generator: torch.Generator,
    batch_size: int | None = None,
    num_vehicles: int | None = None,
) -> VehicleState:
    b = batch_size or config.batch_size
    n = num_vehicles or config.num_vehicles

    pos, heading = road_map.sample_positions(b, n, device, generator)

    length = (
        torch.randn((b, n), device=device, generator=generator) * config.geometry.length_std
        + config.geometry.length_mean
    )
    width = (
        torch.randn((b, n), device=device, generator=generator) * config.geometry.width_std
        + config.geometry.width_mean
    )
    length = torch.clamp(length, 3.5, 6.0)
    width = torch.clamp(width, 1.5, 2.5)

    speed = torch.rand((b, n), device=device, generator=generator) * (
        config.reward.target_speed * 1.5
    )

    active = torch.ones((b, n), device=device, dtype=torch.bool)

    return VehicleState(
        pos=pos,
        heading=heading,
        speed=speed,
        length=length,
        width=width,
        active=active,
        s=None,
    )
