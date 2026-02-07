from __future__ import annotations

import torch
from ppo_driving.core.config import SimulationConfig
from ppo_driving.core.initialization import random_state
from ppo_driving.core.maps import StraightMap
from ppo_driving.core.observation import FeatureObservationModel


def test_preferences_appended_to_observation() -> None:
    config = SimulationConfig()
    config.preferences.enabled = True
    config.preferences.mode = "fixed"
    config.preferences.time_gap_min = 1.5
    config.preferences.distance_min = 3.0
    config.preferences.lat_acc_opt = 2.0
    config.preferences.include_in_obs = True
    config.observation.include_preferences = True

    road_map = StraightMap()
    state = random_state(config, road_map, torch.device("cpu"), torch.Generator())
    obs = FeatureObservationModel(config.observation, road_map).compute(state)

    assert obs.shape[-1] == 25

    expected_acc_weight = config.reward.vel_weight / (4.0 * config.preferences.lat_acc_opt**2)

    pref_time = obs[..., -3]
    pref_dist = obs[..., -2]
    pref_acc = obs[..., -1]

    torch.testing.assert_close(pref_time, torch.full_like(pref_time, 1.5))
    torch.testing.assert_close(pref_dist, torch.full_like(pref_dist, 3.0))
    torch.testing.assert_close(pref_acc, torch.full_like(pref_acc, expected_acc_weight))
