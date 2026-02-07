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

    pref_time_gap, pref_distance, pref_acc_weight = _sample_preferences(
        config, device, generator, b, n
    )

    return VehicleState(
        pos=pos,
        heading=heading,
        speed=speed,
        length=length,
        width=width,
        active=active,
        s=None,
        pref_time_gap=pref_time_gap,
        pref_distance=pref_distance,
        pref_acc_weight=pref_acc_weight,
    )


def _sample_preferences(
    config: SimulationConfig,
    device: torch.device,
    generator: torch.Generator,
    batch_size: int,
    num_vehicles: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    pref = config.preferences
    if not pref.enabled:
        return None, None, None

    if pref.mode == "random":
        time_gap = (
            torch.rand((batch_size, num_vehicles), device=device, generator=generator)
            * (pref.time_gap_range[1] - pref.time_gap_range[0])
            + pref.time_gap_range[0]
        )
        distance = (
            torch.rand((batch_size, num_vehicles), device=device, generator=generator)
            * (pref.distance_range[1] - pref.distance_range[0])
            + pref.distance_range[0]
        )
        lat_acc = (
            torch.rand((batch_size, num_vehicles), device=device, generator=generator)
            * (pref.lat_acc_range[1] - pref.lat_acc_range[0])
            + pref.lat_acc_range[0]
        )
    elif pref.mode == "fixed":
        time_gap = torch.full((batch_size, num_vehicles), pref.time_gap_min, device=device)
        distance = torch.full((batch_size, num_vehicles), pref.distance_min, device=device)
        lat_acc = torch.full((batch_size, num_vehicles), pref.lat_acc_opt, device=device)
    else:
        raise ValueError(f"Unknown preference mode: {pref.mode}")

    acc_weight = config.reward.vel_weight / (4.0 * lat_acc**2)
    return time_gap, distance, acc_weight
