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


def test_text_renderer_masks_and_follow() -> None:
    road_map = StraightMap(length=20.0, lane_width=6.0)
    renderer = TextRenderer(road_map, width=30, height=12, follow_actor=0, follow_margin=6.0)

    pos = torch.tensor([[[5.0, 0.0], [10.0, 0.0]]])
    heading = torch.tensor([[0.0, 0.0]])
    speed = torch.tensor([[0.0, 0.0]])
    length = torch.tensor([[4.5, 4.5]])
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

    collision = torch.tensor([[True, False]])
    offroad = torch.tensor([[False, True]])

    text = renderer.render(
        state,
        clear=False,
        collision_mask=collision,
        offroad_mask=offroad,
    )
    assert "X" in text
    assert "!" in text


def test_text_renderer_axes_and_ids() -> None:
    road_map = StraightMap(length=20.0, lane_width=6.0)
    renderer = TextRenderer(
        road_map,
        width=30,
        height=12,
        show_axes=True,
        show_ids=True,
    )

    pos = torch.tensor([[[5.0, 1.0], [10.0, -1.0]]])
    heading = torch.tensor([[0.0, 0.0]])
    speed = torch.tensor([[0.0, 0.0]])
    length = torch.tensor([[4.5, 4.5]])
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

    text = renderer.render(state, clear=False)
    assert "+" in text
    assert "0" in text
    assert "1" in text


def test_text_renderer_grid_and_legend() -> None:
    road_map = StraightMap(length=20.0, lane_width=6.0)
    renderer = TextRenderer(
        road_map,
        width=20,
        height=10,
        show_grid=True,
        grid_step=4,
        grid_char="*",
        show_centerline=True,
        show_axes=True,
        show_ids=True,
    )

    pos = torch.tensor([[[5.0, 0.0]]])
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
    legend = renderer.legend()
    assert "*" in text
    assert "legend:" in legend
