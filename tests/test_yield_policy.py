from __future__ import annotations

import torch
from ppo_driving.core.maps import RoundaboutMap
from ppo_driving.core.policy import RoundaboutYieldPolicy
from ppo_driving.core.state import VehicleState


def test_roundabout_yield_policy_slows_on_conflict() -> None:
    road_map = RoundaboutMap(radius=10.0, lane_width=4.0, arm_length=20.0, arm_lanes=2)
    policy = RoundaboutYieldPolicy(road_map, target_speed=8.0, yield_time=2.0, yield_distance=5.0)

    pos = torch.tensor([[[12.0, 2.0], [10.0, 0.0]]])
    heading = road_map.lane_heading(pos)
    speed = torch.tensor([[6.0, 6.0]])
    length = torch.tensor([[4.0, 4.0]])
    width = torch.tensor([[2.0, 2.0]])
    active = torch.tensor([[True, True]])

    state = VehicleState(
        pos=pos,
        heading=heading,
        speed=speed,
        length=length,
        width=width,
        active=active,
    )
    obs = torch.zeros((1, 2, 1))

    action = policy.act(obs, state)
    yield_mask = policy.should_yield(state)
    assert bool(yield_mask[0, 0].item()) is True
    assert action.accel[0, 0].item() < 0.0
