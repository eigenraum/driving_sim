from __future__ import annotations

import pytest
from ppo_driving.core.maps import CircleMap, OvalMap, RoundaboutMap, StraightMap


@pytest.mark.parametrize(
    ("road_map", "expected_paths"),
    [
        (StraightMap(length=50.0, lane_width=6.0), 1),
        (CircleMap(radius=20.0, lane_width=6.0), 1),
        (OvalMap(straight_length=40.0, radius=10.0, lane_width=6.0), 1),
        (RoundaboutMap(radius=20.0, lane_width=6.0, arm_length=40.0, arm_lanes=2), 5),
    ],
)
def test_centerline_paths_non_empty(road_map, expected_paths: int) -> None:
    paths = road_map.centerline_paths(32)
    assert len(paths) == expected_paths
    for path in paths:
        assert path.ndim == 2
        assert path.shape[1] == 2
        assert path.numel() > 0
