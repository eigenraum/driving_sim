from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass
class VehicleGeometry:
    length_mean: float = 4.8
    width_mean: float = 1.9
    length_std: float = 0.3
    width_std: float = 0.1
    lf: float = 1.4
    lr: float = 1.6


@dataclass
class VehicleLimits:
    max_steer: float = math.pi / 7.0
    min_accel: float = -7.0
    max_accel: float = 3.0
    min_speed: float = 0.0
    max_speed: float = 40.0


@dataclass
class ObservationConfig:
    lookahead_distances: Sequence[float] = (0.0, 5.0, 10.0, 20.0)
    # Max values used for clipping (roughly aligned with Table 3.1)
    v_max: float = 30.0
    boundary_max: float = 30.0
    d_pre_max: float = 30.0
    d_yield_max: float = 40.0
    d_confl_max: float = 40.0
    d_merge_max: float = 40.0
    d_nonpr_max: float = 40.0
    # Default values for missing relations
    v_pre_default: float = 0.0
    d_pre_default: float = 30.0
    d_yield_default: float = 40.0
    v_confl_default: float = 5.0
    d_confl_default: float = 40.0
    psi_confl_default: float = math.pi / 2.0
    v_confl2_default: float = 5.0
    d_confl2_default: float = 40.0
    d_merge_default: float = 40.0
    v_nonpr_default: float = 0.0
    d_nonpr_default: float = 40.0
    # Standardization (optional)
    standardize: bool = False
    means: Sequence[float] | None = None
    stds: Sequence[float] | None = None
    include_preferences: bool = False


@dataclass
class RayObservationConfig:
    num_rays: int = 9
    fov: float = math.pi
    max_range: float = 50.0
    include_speed: bool = True
    normalize: bool = True


@dataclass
class RewardConfig:
    mode: str = "baseline"
    progress_weight: float = 1.0
    lane_keep_weight: float = 0.5
    collision_weight: float = 10.0
    speed_weight: float = 0.1
    target_speed: float = 8.0
    vel_weight: float = 1.0 / math.log(10.0)
    acc_weight: float = 1.0 / (9.0 * math.log(10.0))
    vel_epsilon: float = 0.1
    offtrack_penalty: float = -100.0
    collision_base_penalty: float = -20.0
    collision_vel_weight: float = 2.0
    time_gap_penalty: float = -10.0
    distance_penalty: float = -10.0
    row_penalty: float = -10.0
    time_gap_min: float = 1.0
    distance_min: float = 2.0
    merge_culpability_distance: float = 5.0


@dataclass
class PreferenceConfig:
    enabled: bool = False
    mode: str = "fixed"  # fixed|random
    time_gap_min: float = 1.0
    distance_min: float = 2.0
    lat_acc_opt: float = 1.5
    time_gap_range: Sequence[float] = (0.5, 2.0)
    distance_range: Sequence[float] = (1.0, 6.0)
    lat_acc_range: Sequence[float] = (1.5, 4.0)
    include_in_obs: bool = False


@dataclass
class StraightMapConfig:
    length: float = 200.0
    lane_width: float = 7.0


@dataclass
class CircleMapConfig:
    radius: float = 25.0
    lane_width: float = 7.0
    clockwise: bool = False


@dataclass
class OvalMapConfig:
    straight_length: float = 150.0
    radius: float = 15.0
    lane_width: float = 5.0
    clockwise: bool = False


@dataclass
class RoundaboutMapConfig:
    radius: float = 30.0
    lane_width: float = 7.0
    arm_length: float = 50.0
    arm_width: float | None = None
    arm_lanes: int = 2
    clockwise: bool = False


@dataclass
class MapConfig:
    straight: StraightMapConfig = field(default_factory=StraightMapConfig)
    circle: CircleMapConfig = field(default_factory=CircleMapConfig)
    oval: OvalMapConfig = field(default_factory=OvalMapConfig)
    roundabout: RoundaboutMapConfig = field(default_factory=RoundaboutMapConfig)


@dataclass
class SimulationConfig:
    dt: float = 0.2
    batch_size: int = 1
    num_vehicles: int = 8
    device: str = "cpu"
    seed: int | None = None
    observation_type: str = "feature"
    geometry: VehicleGeometry = field(default_factory=VehicleGeometry)
    limits: VehicleLimits = field(default_factory=VehicleLimits)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    ray_observation: RayObservationConfig = field(default_factory=RayObservationConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    preferences: PreferenceConfig = field(default_factory=PreferenceConfig)
    maps: MapConfig = field(default_factory=MapConfig)
