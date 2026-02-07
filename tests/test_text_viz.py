from __future__ import annotations

import torch
from ppo_driving.core.maps import StraightMap
from ppo_driving.core.state import VehicleState
from ppo_driving.viz.text_viz import TextRenderer


def test_text_renderer_smoke() -> None:
    road_map = StraightMap(length=50.0, lane_width=6.0)
    renderer = TextRenderer(road_map, width=40, height=15)

    pos = torch.tensor([[[10.0, 0.0]]])
    heading = torch.tensor([[0.0]])
    speed = torch.tensor([[0.0]])
    length = torch.tensor([[4.5]])
    width = torch.tensor([[2.0]])
    active = torch.tensor([[True]])

    state = VehicleState(
        pos=pos,
        heading=heading,
        speed=speed,
        length=length,
        width=width,
        active=active,
    )

    text = renderer.render(state, clear=False)
    assert isinstance(text, str)
    assert "\n" in text
