from __future__ import annotations

import torch
from ppo_driving.core.maps import OvalMap


def test_oval_map_bottom_straight() -> None:
    road_map = OvalMap(straight_length=100.0, radius=10.0, lane_width=4.0)
    pos = torch.tensor([[[10.0, -10.0]]])
    dl, dr = road_map.distance_to_boundaries(pos)
    torch.testing.assert_close(dl.squeeze(), torch.tensor(2.0))
    torch.testing.assert_close(dr.squeeze(), torch.tensor(2.0))

    direction = road_map.lane_direction(pos)
    torch.testing.assert_close(direction.squeeze(), torch.tensor([1.0, 0.0]))

    s = road_map.s_coordinate(pos)
    torch.testing.assert_close(s.squeeze(), torch.tensor(10.0))
