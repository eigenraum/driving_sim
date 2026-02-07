from __future__ import annotations

import torch
from ppo_driving.core.config import RewardConfig, VehicleGeometry
from ppo_driving.core.maps import StraightMap
from ppo_driving.core.rewards import RewardFunction
from ppo_driving.core.state import Action, VehicleState


def make_state(speed: float, y: float = 0.0) -> VehicleState:
    return VehicleState(
        pos=torch.tensor([[[0.0, y]]]),
        heading=torch.tensor([[0.0]]),
        speed=torch.tensor([[speed]]),
        length=torch.tensor([[4.0]]),
        width=torch.tensor([[2.0]]),
        active=torch.tensor([[True]]),
    )


def test_sackmann_single_velocity_reward_only() -> None:
    config = RewardConfig(mode="sackmann_single")
    geometry = VehicleGeometry()
    reward_fn = RewardFunction(config, StraightMap(), geometry)

    state = make_state(speed=10.0)
    action = Action(accel=torch.tensor([[0.0]]), steer=torch.tensor([[0.0]]))
    reward, _ = reward_fn.compute(state, action, dt=0.2)

    expected = config.vel_weight * torch.log(torch.tensor(10.0))
    torch.testing.assert_close(reward.squeeze(), expected)


def test_sackmann_single_offroad_penalty() -> None:
    config = RewardConfig(mode="sackmann_single")
    geometry = VehicleGeometry()
    road_map = StraightMap(lane_width=7.0)
    reward_fn = RewardFunction(config, road_map, geometry)

    state = make_state(speed=5.0, y=10.0)
    action = Action(accel=torch.tensor([[0.0]]), steer=torch.tensor([[0.0]]))
    reward, info = reward_fn.compute(state, action, dt=0.2)

    vel_term = config.vel_weight * torch.log(torch.tensor(5.0))
    expected = vel_term + config.offtrack_penalty
    torch.testing.assert_close(reward.squeeze(), expected)
    assert info["offroad"].item() is True


def test_sackmann_single_accel_penalties() -> None:
    config = RewardConfig(mode="sackmann_single")
    geometry = VehicleGeometry()
    reward_fn = RewardFunction(config, StraightMap(), geometry)

    state = make_state(speed=12.0)
    action = Action(accel=torch.tensor([[1.5]]), steer=torch.tensor([[0.1]]))
    reward, info = reward_fn.compute(state, action, dt=0.2)

    speed = state.speed.squeeze()
    steer = action.steer.squeeze()
    beta = torch.atan((geometry.lr / (geometry.lf + geometry.lr)) * torch.tan(steer))
    heading_dot = speed * torch.sin(beta) / geometry.lr
    accel_lat = speed * heading_dot

    vel_term = config.vel_weight * torch.log(speed)
    accel_penalty = config.acc_weight * (action.accel.squeeze() ** 2 + accel_lat**2)
    expected = vel_term - accel_penalty

    torch.testing.assert_close(reward.squeeze(), expected)
    torch.testing.assert_close(info["accel_lat"].squeeze(), accel_lat)
