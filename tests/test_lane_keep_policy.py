from __future__ import annotations

import torch
from ppo_driving.core.maps import StraightMap
from ppo_driving.core.policy import LaneKeepPolicy
from ppo_driving.core.state import VehicleState


def test_lane_keep_policy_steers_toward_center() -> None:
    road_map = StraightMap(length=100.0, lane_width=10.0)
    policy = LaneKeepPolicy(road_map, target_speed=8.0)

    pos = torch.tensor([[[10.0, 2.5], [10.0, -2.5]]])
    heading = torch.zeros((1, 2))
    speed = torch.tensor([[5.0, 5.0]])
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
    assert action.steer[0, 0].item() < 0.0
    assert action.steer[0, 1].item() > 0.0
