from __future__ import annotations

import torch
from ppo_driving.core.maps import RoundaboutMap


def test_roundabout_segment_id() -> None:
    road_map = RoundaboutMap(radius=10.0, lane_width=4.0, arm_length=20.0)
    pos = torch.tensor(
        [
            [
                [20.0, 0.0],
                [0.0, 20.0],
                [-20.0, 0.0],
                [0.0, -20.0],
                [10.0, 0.0],
            ]
        ]
    )
    segments = road_map.segment_id(pos)
    expected = torch.tensor([[1, 2, 3, 4, 0]])
    torch.testing.assert_close(segments, expected)

    wrap_mask = road_map.wrap_mask(segments)
    assert wrap_mask[0, -1].item() is True
    assert wrap_mask[0, 0].item() is False


def test_roundabout_arm_lane_boundaries() -> None:
    road_map = RoundaboutMap(radius=10.0, lane_width=4.0, arm_length=20.0, arm_lanes=2)
    pos = torch.tensor([[[12.0, 2.0]]])
    dl, dr = road_map.distance_to_boundaries(pos)
    torch.testing.assert_close(dl, torch.tensor([[2.0]]))
    torch.testing.assert_close(dr, torch.tensor([[2.0]]))


def test_roundabout_lane_s_coordinate_direction() -> None:
    road_map = RoundaboutMap(radius=10.0, lane_width=4.0, arm_length=20.0, arm_lanes=2)
    pos_inbound = torch.tensor([[[12.0, 2.0]]])
    pos_outbound = torch.tensor([[[12.0, -2.0]]])
    s_in = road_map.s_coordinate(pos_inbound)
    s_out = road_map.s_coordinate(pos_outbound)
    torch.testing.assert_close(s_in, torch.tensor([[18.0]]))
    torch.testing.assert_close(s_out, torch.tensor([[2.0]]))
