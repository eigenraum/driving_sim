from __future__ import annotations

import math

import torch
from ppo_driving.core.config import RayObservationConfig
from ppo_driving.core.maps import RoundaboutMap, StraightMap
from ppo_driving.core.observation import RayObservationModel
from ppo_driving.core.state import VehicleState


def make_state(pos: torch.Tensor) -> VehicleState:
    batch, num, _ = pos.shape
    heading = torch.zeros((batch, num))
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


def test_ray_boundary_distances_up_down() -> None:
    ray_cfg = RayObservationConfig(
        num_rays=3,
        fov=math.pi,
        max_range=50.0,
        include_speed=False,
        normalize=False,
    )
    road_map = StraightMap(length=100.0, lane_width=10.0)
    model = RayObservationModel(ray_cfg, road_map)

    state = make_state(torch.tensor([[[0.0, 0.0]]]))
    obs = model.compute(state)

    vehicle_hits = obs[0, 0, : ray_cfg.num_rays]
    boundary_hits = obs[0, 0, ray_cfg.num_rays : 2 * ray_cfg.num_rays]

    assert torch.allclose(vehicle_hits, torch.full_like(vehicle_hits, ray_cfg.max_range))
    assert torch.allclose(
        boundary_hits,
        torch.tensor([5.0, ray_cfg.max_range, 5.0]),
        atol=1e-3,
    )


def test_ray_boundary_distance_at_angle() -> None:
    ray_cfg = RayObservationConfig(
        num_rays=5,
        fov=math.pi,
        max_range=50.0,
        include_speed=False,
        normalize=False,
    )
    road_map = StraightMap(length=100.0, lane_width=10.0)
    model = RayObservationModel(ray_cfg, road_map)

    state = make_state(torch.tensor([[[0.0, 0.0]]]))
    obs = model.compute(state)

    boundary_hits = obs[0, 0, ray_cfg.num_rays : 2 * ray_cfg.num_rays]
    # Ray index 3 corresponds to +pi/4 for num_rays=5, fov=pi
    expected = 5.0 / math.sin(math.pi / 4.0)
    assert abs(float(boundary_hits[3]) - expected) < 1e-3


def test_ray_vehicle_hit_distance() -> None:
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
    state = make_state(pos)
    obs = model.compute(state)

    vehicle_hits = obs[0, 0, : ray_cfg.num_rays]
    # Ray index 1 corresponds to angle 0 (forward)
    assert abs(float(vehicle_hits[1]) - 8.0) < 1e-3
    assert float(vehicle_hits[0]) == ray_cfg.max_range
    assert float(vehicle_hits[2]) == ray_cfg.max_range


def test_roundabout_ray_hits_arm_end() -> None:
    ray_cfg = RayObservationConfig(
        num_rays=1,
        fov=0.0,
        max_range=100.0,
        include_speed=False,
        normalize=False,
    )
    road_map = RoundaboutMap(radius=10.0, lane_width=4.0, arm_length=20.0, arm_lanes=2)
    model = RayObservationModel(ray_cfg, road_map)

    pos = torch.tensor([[[12.0, 2.0]]])
    heading = torch.tensor([[0.0]])
    speed = torch.tensor([[0.0]])
    length = torch.tensor([[4.0]])
    width = torch.tensor([[2.0]])
    active = torch.tensor([[True]])
    state = VehicleState(
        pos=pos, heading=heading, speed=speed, length=length, width=width, active=active
    )

    obs = model.compute(state)
    boundary = obs[0, 0, 1]
    torch.testing.assert_close(boundary, torch.tensor(18.0))
