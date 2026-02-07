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
