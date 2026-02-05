from __future__ import annotations

import math

import torch
from ppo_driving.core.config import RayObservationConfig
from ppo_driving.core.maps import StraightMap
from ppo_driving.core.observation import RayObservationModel
from ppo_driving.core.state import VehicleState


def make_state(pos: torch.Tensor, heading: torch.Tensor) -> VehicleState:
    batch, num, _ = pos.shape
    speed = torch.zeros((batch, num))
    length = torch.full((batch, num), 4.0)
    width = torch.full((batch, num), 2.0)
    active = torch.ones((batch, num), dtype=torch.bool)
    return VehicleState(
        pos=pos,
        heading=heading,
        speed=speed,
        length=length,
        width=width,
        active=active,
        s=None,
    )


def test_ray_vehicle_hit_with_heading() -> None:
    ray_cfg = RayObservationConfig(
        num_rays=3,
        fov=math.pi,
        max_range=50.0,
        include_speed=False,
        normalize=False,
    )
    road_map = StraightMap(length=100.0, lane_width=10.0)
    model = RayObservationModel(ray_cfg, road_map)

    pos = torch.tensor([[[0.0, 0.0], [0.0, 10.0]]])
    heading = torch.tensor([[math.pi / 2.0, 0.0]])
    state = make_state(pos, heading=heading)
    obs = model.compute(state)

    vehicle_hits = obs[0, 0, : ray_cfg.num_rays]
    assert abs(float(vehicle_hits[1]) - 8.0) < 1e-3
    assert float(vehicle_hits[0]) == ray_cfg.max_range
    assert float(vehicle_hits[2]) == ray_cfg.max_range


def test_ray_vehicle_hit_side_with_heading() -> None:
    ray_cfg = RayObservationConfig(
        num_rays=3,
        fov=math.pi,
        max_range=50.0,
        include_speed=False,
        normalize=False,
    )
    road_map = StraightMap(length=100.0, lane_width=10.0)
    model = RayObservationModel(ray_cfg, road_map)

    pos = torch.tensor([[[0.0, 0.0], [10.0, 0.0]]])
    heading = torch.tensor([[math.pi / 2.0, 0.0]])
    state = make_state(pos, heading=heading)
    obs = model.compute(state)

    vehicle_hits = obs[0, 0, : ray_cfg.num_rays]
    # For heading pi/2, ray index 0 points along +x.
    assert abs(float(vehicle_hits[0]) - 8.0) < 1e-3
    assert float(vehicle_hits[1]) == ray_cfg.max_range
    assert float(vehicle_hits[2]) == ray_cfg.max_range


def test_ray_boundary_forward_with_heading() -> None:
    ray_cfg = RayObservationConfig(
        num_rays=3,
        fov=math.pi,
        max_range=50.0,
        include_speed=False,
        normalize=False,
    )
    road_map = StraightMap(length=100.0, lane_width=10.0)
    model = RayObservationModel(ray_cfg, road_map)

    state = make_state(torch.tensor([[[0.0, 0.0]]]), heading=torch.tensor([[math.pi / 2.0]]))
    obs = model.compute(state)

    boundary_hits = obs[0, 0, ray_cfg.num_rays : 2 * ray_cfg.num_rays]
    assert abs(float(boundary_hits[1]) - 5.0) < 1e-3
