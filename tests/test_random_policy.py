from __future__ import annotations

import torch
from ppo_driving.core.config import VehicleLimits
from ppo_driving.core.maps import StraightMap
from ppo_driving.core.policy import (
    BrakePolicy,
    CoastPolicy,
    ConstantSpeedPolicy,
    EpsilonRandomPolicyWrapper,
    NoisyPolicyWrapper,
    RandomPolicy,
)
from ppo_driving.core.state import VehicleState


def _make_state() -> VehicleState:
    pos = torch.tensor([[[0.0, 0.0], [1.0, 0.5]]])
    heading = torch.zeros((1, 2))
    speed = torch.zeros((1, 2))
    length = torch.full((1, 2), 4.5)
    width = torch.full((1, 2), 2.0)
    active = torch.tensor([[True, False]])
    return VehicleState(
        pos=pos,
        heading=heading,
        speed=speed,
        length=length,
        width=width,
        active=active,
    )


def test_random_policy_within_limits() -> None:
    limits = VehicleLimits(min_accel=-2.0, max_accel=2.0, max_steer=0.4)
    generator = torch.Generator().manual_seed(42)
    policy = RandomPolicy(limits, generator=generator)
    state = _make_state()
    obs = torch.zeros((1, 2, 1))

    action = policy.act(obs, state)
    assert action.accel.shape == state.speed.shape
    assert action.steer.shape == state.speed.shape
    assert action.accel.min().item() >= limits.min_accel - 1e-6
    assert action.accel.max().item() <= limits.max_accel + 1e-6
    assert action.steer.min().item() >= -limits.max_steer - 1e-6
    assert action.steer.max().item() <= limits.max_steer + 1e-6
    assert action.accel[0, 1].item() == 0.0
    assert action.steer[0, 1].item() == 0.0


def test_noisy_policy_zero_std_matches_base() -> None:
    road_map = StraightMap(length=50.0, lane_width=6.0)
    base = ConstantSpeedPolicy(road_map, target_speed=0.0)
    policy = NoisyPolicyWrapper(base, accel_std=0.0, steer_std=0.0)
    state = _make_state()
    obs = torch.zeros((1, 2, 1))

    base_action = base.act(obs, state)
    noisy_action = policy.act(obs, state)

    assert torch.allclose(base_action.accel, noisy_action.accel)
    assert torch.allclose(base_action.steer, noisy_action.steer)


def test_brake_policy_applies_negative_accel() -> None:
    policy = BrakePolicy(brake_accel=-3.0)
    state = _make_state()
    obs = torch.zeros((1, 2, 1))

    action = policy.act(obs, state)
    assert action.accel[0, 0].item() < 0.0
    assert action.steer[0, 0].item() == 0.0
    assert action.accel[0, 1].item() == 0.0
    assert action.steer[0, 1].item() == 0.0


def test_coast_policy_zero_action() -> None:
    policy = CoastPolicy()
    state = _make_state()
    obs = torch.zeros((1, 2, 1))

    action = policy.act(obs, state)
    assert action.accel[0, 0].item() == 0.0
    assert action.steer[0, 0].item() == 0.0
    assert action.accel[0, 1].item() == 0.0
    assert action.steer[0, 1].item() == 0.0


def test_epsilon_wrapper_zero_matches_base() -> None:
    limits = VehicleLimits(min_accel=-2.0, max_accel=2.0, max_steer=0.4)
    road_map = StraightMap(length=50.0, lane_width=6.0)
    base = ConstantSpeedPolicy(road_map, target_speed=0.0)
    policy = EpsilonRandomPolicyWrapper(base, limits, epsilon=0.0)
    state = _make_state()
    obs = torch.zeros((1, 2, 1))

    base_action = base.act(obs, state)
    epsilon_action = policy.act(obs, state)

    assert torch.allclose(base_action.accel, epsilon_action.accel)
    assert torch.allclose(base_action.steer, epsilon_action.steer)


def test_epsilon_wrapper_one_uses_random() -> None:
    limits = VehicleLimits(min_accel=-2.0, max_accel=2.0, max_steer=0.4)
    generator = torch.Generator().manual_seed(7)
    road_map = StraightMap(length=50.0, lane_width=6.0)
    base = ConstantSpeedPolicy(road_map, target_speed=0.0)
    policy = EpsilonRandomPolicyWrapper(base, limits, epsilon=1.0, generator=generator)
    state = _make_state()
    obs = torch.zeros((1, 2, 1))

    base_action = base.act(obs, state)
    epsilon_action = policy.act(obs, state)

    assert not torch.allclose(base_action.accel, epsilon_action.accel)
    assert not torch.allclose(base_action.steer, epsilon_action.steer)
    assert epsilon_action.accel[0, 1].item() == 0.0
    assert epsilon_action.steer[0, 1].item() == 0.0
