from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

import torch

from ppo_driving.core.config import SimulationConfig
from ppo_driving.core.config_loader import apply_config, load_yaml_config
from ppo_driving.core.initialization import random_state
from ppo_driving.core.maps import BaseMap, CircleMap, OvalMap, RoundaboutMap, StraightMap
from ppo_driving.core.policy import (
    BrakePolicy,
    CoastPolicy,
    ConstantSpeedPolicy,
    EpsilonRandomPolicyWrapper,
    LaneKeepPolicy,
    NoisyPolicyWrapper,
    RandomPolicy,
    RoundaboutYieldPolicy,
)
from ppo_driving.core.rewards import RewardFunction
from ppo_driving.core.simulator import Simulator
from ppo_driving.core.state import VehicleState
from ppo_driving.rl.tracking import config_to_dict
from ppo_driving.viz.pygame_viz import PygameRenderer
from ppo_driving.viz.text_viz import TextRenderer


def build_map(name: str, config: SimulationConfig) -> BaseMap:
    if name == "straight":
        cfg = config.maps.straight
        return StraightMap(length=cfg.length, lane_width=cfg.lane_width)
    if name == "circle":
        cfg = config.maps.circle
        return CircleMap(radius=cfg.radius, lane_width=cfg.lane_width, clockwise=cfg.clockwise)
    if name == "oval":
        cfg = config.maps.oval
        return OvalMap(
            straight_length=cfg.straight_length,
            radius=cfg.radius,
            lane_width=cfg.lane_width,
            clockwise=cfg.clockwise,
        )
    if name == "roundabout":
        cfg = config.maps.roundabout
        return RoundaboutMap(
            radius=cfg.radius,
            lane_width=cfg.lane_width,
            arm_length=cfg.arm_length,
            arm_width=cfg.arm_width,
            arm_lanes=cfg.arm_lanes,
            clockwise=cfg.clockwise,
        )
    raise ValueError(f"Unknown map: {name}")


def _roundabout_lane_centers(road_map: RoundaboutMap) -> list[float]:
    lane_width = road_map.arm_width / float(road_map.arm_lanes)
    half = road_map.arm_width / 2.0
    return [(-half + lane_width * (i + 0.5)) for i in range(road_map.arm_lanes)]


def _scenario_state(
    config: SimulationConfig,
    road_map: BaseMap,
    scenario: str,
    device: torch.device,
    generator: torch.Generator,
    batch_size: int,
    num_vehicles: int,
) -> VehicleState:
    state = random_state(config, road_map, device, generator, batch_size, num_vehicles)
    state.active = torch.zeros_like(state.active)

    if not isinstance(road_map, RoundaboutMap):
        return state

    lane_centers = _roundabout_lane_centers(road_map)
    if not lane_centers:
        return state

    inbound_east = max(lane_centers)
    outbound_east = min(lane_centers)
    inbound_west = min(lane_centers)
    outbound_west = max(lane_centers)
    inbound_north = min(lane_centers)
    outbound_north = max(lane_centers)
    inbound_south = max(lane_centers)
    outbound_south = min(lane_centers)

    pos_list: list[tuple[float, float]] = []
    if scenario == "merge":
        pos_list = [
            (road_map.radius + road_map.arm_length - 6.0, inbound_east),
            (road_map.radius * math.cos(-0.2), road_map.radius * math.sin(-0.2)),
        ]
    elif scenario == "four_way":
        d = road_map.arm_length - 10.0
        pos_list = [
            (road_map.radius + d, inbound_east),
            (-road_map.radius - d, inbound_west),
            (inbound_north, road_map.radius + d),
            (inbound_south, -road_map.radius - d),
        ]
    elif scenario == "ring":
        angles = [0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0]
        pos_list = [(road_map.radius * math.cos(a), road_map.radius * math.sin(a)) for a in angles]
    elif scenario == "outbound":
        d = road_map.arm_length - 12.0
        pos_list = [
            (road_map.radius + d, outbound_east),
            (-road_map.radius - d, outbound_west),
            (outbound_north, road_map.radius + d),
            (outbound_south, -road_map.radius - d),
        ]

    count = min(len(pos_list), num_vehicles)
    if count == 0:
        return state

    pos = torch.tensor(pos_list[:count], device=device).unsqueeze(0)
    heading = road_map.lane_heading(pos)
    speed = torch.full((1, count), config.reward.target_speed, device=device)

    state.pos[:, :count] = pos
    state.heading[:, :count] = heading
    state.speed[:, :count] = speed
    state.active[:, :count] = True
    return state


def _print_map_info(road_map: BaseMap) -> None:
    if isinstance(road_map, StraightMap):
        print(f"map=straight length={road_map.length():.1f} lane_width={road_map.lane_width:.1f}")
        return
    if isinstance(road_map, CircleMap):
        print(
            f"map=circle radius={road_map.radius:.1f} lane_width={road_map.lane_width:.1f} "
            f"clockwise={road_map.clockwise}"
        )
        return
    if isinstance(road_map, OvalMap):
        print(
            f"map=oval straight_length={road_map.straight_length:.1f} radius={road_map.radius:.1f} "
            f"lane_width={road_map.lane_width:.1f} clockwise={road_map.clockwise}"
        )
        return
    if isinstance(road_map, RoundaboutMap):
        print(
            f"map=roundabout radius={road_map.radius:.1f} lane_width={road_map.lane_width:.1f} "
            f"arm_length={road_map.arm_length:.1f} arm_width={road_map.arm_width:.1f} "
            f"arm_lanes={road_map.arm_lanes} clockwise={road_map.clockwise}"
        )


def _map_info_dict(road_map: BaseMap) -> dict[str, float | int | str | bool]:
    if isinstance(road_map, StraightMap):
        return {
            "map": "straight",
            "length": road_map.length(),
            "lane_width": road_map.lane_width,
        }
    if isinstance(road_map, CircleMap):
        return {
            "map": "circle",
            "radius": road_map.radius,
            "lane_width": road_map.lane_width,
            "clockwise": road_map.clockwise,
        }
    if isinstance(road_map, OvalMap):
        return {
            "map": "oval",
            "straight_length": road_map.straight_length,
            "radius": road_map.radius,
            "lane_width": road_map.lane_width,
            "clockwise": road_map.clockwise,
        }
    if isinstance(road_map, RoundaboutMap):
        return {
            "map": "roundabout",
            "radius": road_map.radius,
            "lane_width": road_map.lane_width,
            "arm_length": road_map.arm_length,
            "arm_width": road_map.arm_width,
            "arm_lanes": road_map.arm_lanes,
            "clockwise": road_map.clockwise,
        }
    return {"map": "unknown"}


def _print_map_bounds(road_map: BaseMap) -> None:
    renderer = TextRenderer(road_map)
    min_x, max_x, min_y, max_y = renderer.bounds
    print(f"bounds=({min_x:.1f},{max_x:.1f},{min_y:.1f},{max_y:.1f})")


def _map_bounds_dict(road_map: BaseMap) -> dict[str, float]:
    renderer = TextRenderer(road_map)
    min_x, max_x, min_y, max_y = renderer.bounds
    return {"min_x": min_x, "max_x": max_x, "min_y": min_y, "max_y": max_y}


def _write_json(payload: object, path: str) -> None:
    if path == "-":
        print(json.dumps(payload, indent=2))
        return
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def summarize(step: int, reward: torch.Tensor, state_speed: torch.Tensor) -> str:
    r = reward.mean().item()
    v = state_speed.mean().item()
    return f"step={step} mean_reward={r:.3f} mean_speed={v:.2f}"


def _reset_mask(sim: Simulator, state: VehicleState, mask: torch.Tensor | None) -> VehicleState:
    if mask is None:
        batch_size, num_vehicles = state.pos.shape[:2]
        return sim.reset(batch_size=batch_size, num_vehicles=num_vehicles)
    mask = mask.bool()
    if not mask.any():
        return state
    batch_size, num_vehicles = state.pos.shape[:2]
    new_state = random_state(
        sim.config,
        sim.road_map,
        sim.device,
        sim._generator,
        batch_size=batch_size,
        num_vehicles=num_vehicles,
    )
    state.pos = torch.where(mask.unsqueeze(-1), new_state.pos, state.pos)
    state.heading = torch.where(mask, new_state.heading, state.heading)
    state.speed = torch.where(mask, new_state.speed, state.speed)
    state.length = torch.where(mask, new_state.length, state.length)
    state.width = torch.where(mask, new_state.width, state.width)
    state.active = torch.where(mask, new_state.active, state.active)
    state.s = None
    if state.pref_time_gap is not None and new_state.pref_time_gap is not None:
        state.pref_time_gap = torch.where(mask, new_state.pref_time_gap, state.pref_time_gap)
    if state.pref_distance is not None and new_state.pref_distance is not None:
        state.pref_distance = torch.where(mask, new_state.pref_distance, state.pref_distance)
    if state.pref_acc_weight is not None and new_state.pref_acc_weight is not None:
        state.pref_acc_weight = torch.where(mask, new_state.pref_acc_weight, state.pref_acc_weight)
    return state


def _apply_active_vehicles(state: VehicleState, count: int | None) -> VehicleState:
    if count is None:
        return state
    count = max(0, int(count))
    batch, num_vehicles = state.active.shape
    mask = torch.zeros((batch, num_vehicles), device=state.active.device, dtype=torch.bool)
    if count > 0:
        mask[:, : min(count, num_vehicles)] = True
    state.active = mask
    state.speed = torch.where(mask, state.speed, torch.zeros_like(state.speed))
    return state


@dataclass
class InteractiveSession:
    map_name: str
    policy_name: str
    scenario_name: str
    sim: Simulator
    road_map: BaseMap
    state: VehicleState
    renderer: PygameRenderer | None
    text_renderer: TextRenderer | None


@dataclass
class SummaryStats:
    reward_sum: float = 0.0
    offroad_sum: float = 0.0
    collision_sum: float = 0.0
    speed_sum: float = 0.0
    active_sum: float = 0.0
    steps: int = 0
    breakdown_sum: dict[str, float] = field(default_factory=dict)
    breakdown_count: dict[str, int] = field(default_factory=dict)


@dataclass
class ObsSummary:
    count: int = 0
    mean: torch.Tensor | None = None
    m2: torch.Tensor | None = None

    def update(self, values: torch.Tensor) -> None:
        if values.numel() == 0:
            return
        if values.ndim == 1:
            values = values.unsqueeze(0)
        batch_count = values.shape[0]
        batch_mean = values.mean(dim=0)
        batch_var = values.var(dim=0, unbiased=False)
        if self.mean is None:
            self.mean = batch_mean
            self.m2 = batch_var * batch_count
            self.count = batch_count
            return
        total_count = self.count + batch_count
        delta = batch_mean - self.mean
        new_mean = self.mean + delta * (batch_count / total_count)
        self.m2 = (
            self.m2
            + batch_var * batch_count
            + delta * delta * (self.count * batch_count / total_count)
        )
        self.mean = new_mean
        self.count = total_count

    def summary(self) -> dict[str, list[float]]:
        if self.mean is None or self.m2 is None or self.count <= 0:
            return {}
        variance = self.m2 / self.count
        std = torch.sqrt(torch.clamp(variance, min=0.0))
        return {
            "mean": self.mean.detach().cpu().tolist(),
            "std": std.detach().cpu().tolist(),
            "count": float(self.count),
        }


@dataclass
class ResetStats:
    offroad: int = 0
    collision: int = 0
    max_steps: int = 0


def _summary_update(
    stats: SummaryStats, result, state: VehicleState, include_breakdown: bool
) -> None:
    stats.reward_sum += float(result.reward.mean().item())
    stats.offroad_sum += float(result.info["offroad"].float().mean().item())
    stats.collision_sum += float(result.info["collision"].float().mean().item())
    active = state.active.float()
    active_count = float(active.sum().item())
    mean_speed = float((state.speed * active).sum().item() / max(active_count, 1.0))
    stats.speed_sum += mean_speed
    stats.active_sum += active_count
    stats.steps += 1
    if include_breakdown:
        for key, value in result.info.items():
            if not isinstance(value, torch.Tensor):
                continue
            mean_val = float(value.float().mean().item())
            stats.breakdown_sum[key] = stats.breakdown_sum.get(key, 0.0) + mean_val
            stats.breakdown_count[key] = stats.breakdown_count.get(key, 0) + 1


def _summary_report(stats: SummaryStats) -> dict[str, object]:
    if stats.steps <= 0:
        return {}
    report = {
        "mean_reward": stats.reward_sum / stats.steps,
        "offroad_rate": stats.offroad_sum / stats.steps,
        "collision_rate": stats.collision_sum / stats.steps,
        "mean_speed": stats.speed_sum / stats.steps,
        "mean_active": stats.active_sum / stats.steps,
        "steps": float(stats.steps),
    }
    breakdown = {}
    for key, total in stats.breakdown_sum.items():
        count = stats.breakdown_count.get(key, 0)
        if count:
            breakdown[key] = total / count
    if breakdown:
        report["reward_breakdown"] = breakdown
    return report


def _state_to_device(state: VehicleState, device: torch.device) -> VehicleState:
    state.pos = state.pos.to(device)
    state.heading = state.heading.to(device)
    state.speed = state.speed.to(device)
    state.length = state.length.to(device)
    state.width = state.width.to(device)
    state.active = state.active.to(device)
    if state.pref_time_gap is not None:
        state.pref_time_gap = state.pref_time_gap.to(device)
    if state.pref_distance is not None:
        state.pref_distance = state.pref_distance.to(device)
    if state.pref_acc_weight is not None:
        state.pref_acc_weight = state.pref_acc_weight.to(device)
    return state


def _load_state(path: str, device: torch.device) -> VehicleState:
    payload = torch.load(path, map_location=device)
    state = payload["state"] if isinstance(payload, dict) and "state" in payload else payload
    if not isinstance(state, VehicleState):
        raise ValueError("Loaded state is not a VehicleState.")
    return _state_to_device(state, device)


def _save_state(path: str, state: VehicleState, config: SimulationConfig, meta: dict) -> None:
    payload = {
        "state": state,
        "sim": config_to_dict(config),
        "meta": meta,
    }
    torch.save(payload, path)


def run_steps(
    sim: Simulator,
    state,
    steps: int,
    renderer: PygameRenderer | None,
    debug: bool,
    text_renderer: TextRenderer | None,
    args: argparse.Namespace,
    episode_steps: int,
    dump_handle: TextIO | None,
    dump_obs_handle: TextIO | None,
    stats: SummaryStats | None,
    obs_summary: ObsSummary | None,
    trajectory_writer: csv.writer | None,
    trajectory_actor: int | None,
    action_writer: csv.writer | None,
    state_writer: csv.writer | None,
    reward_writer: csv.writer | None,
    reward_keys: list[str],
    reward_header_written: list[bool] | None,
    obs_writer: csv.writer | None,
    obs_header_written: list[bool] | None,
    obs_flat: bool,
    render_snapshot_dir: Path | None,
    text_snapshot_dir: Path | None,
    include_breakdown: bool,
    reset_stats: ResetStats | None,
    metrics_writer: csv.writer | None,
    start_time: float,
    max_runtime_seconds: float | None,
) -> tuple[VehicleState, bool, int, SummaryStats | None, str | None]:
    legend_shown = False
    last_text = None
    if reward_header_written is None:
        reward_header_written = [True]

    def _actor_list(actor: int | None, num: int) -> list[int]:
        if actor is None:
            return list(range(num))
        if 0 <= actor < num:
            return [actor]
        return []

    def _iter_actors(
        actor: int | None, num: int, active_mask: torch.Tensor, only_active: bool
    ) -> list[int]:
        actors = _actor_list(actor, num)
        if not only_active:
            return actors
        return [idx for idx in actors if bool(active_mask[idx].item())]

    for k in range(steps):
        if max_runtime_seconds is not None and (time.time() - start_time) >= max_runtime_seconds:
            print("Stopping: max runtime reached.")
            return state, False, episode_steps, stats, last_text
        result = sim.step(state)
        state = result.state
        if args.check_nan or args.stop_on_nan:
            non_finite_state = (
                not torch.isfinite(state.pos).all()
                or not torch.isfinite(state.heading).all()
                or not torch.isfinite(state.speed).all()
            )
            non_finite_action = (
                not torch.isfinite(result.action.accel).all()
                or not torch.isfinite(result.action.steer).all()
            )
            if non_finite_state or non_finite_action:
                if args.check_nan:
                    raise ValueError("Non-finite values detected in state/action.")
                print("Stopping: non-finite values detected.")
                return state, False, episode_steps, stats, last_text
        if stats is not None:
            _summary_update(stats, result, state, include_breakdown)
        render_now = renderer is not None and (args.render_every <= 1 or k % args.render_every == 0)
        if render_now:
            info_text = None
            if debug or args.render_hud:
                offroad = float(result.info["offroad"].float().mean().item())
                collision = float(result.info["collision"].float().mean().item())
                active = state.active.float()
                active_count = float(active.sum().item())
                mean_speed = float((state.speed * active).sum().item() / max(active_count, 1.0))
                info_text = (
                    f"step={k} mean_reward={result.reward.mean().item():.3f} "
                    f"mean_speed={mean_speed:.2f} offroad={offroad:.2f} "
                    f"collision={collision:.2f} active={int(active_count)}"
                )
            obs = None
            if renderer.show_observation:
                obs = sim.observation_model.compute(state)
            if not renderer.render(
                state,
                info_text=info_text,
                obs=obs,
                collision_mask=result.info["collision"],
                offroad_mask=result.info["offroad"],
            ):
                return state, False, episode_steps, stats, last_text
            if render_snapshot_dir is not None and (
                args.render_snapshot_every <= 1 or k % args.render_snapshot_every == 0
            ):
                frame_path = render_snapshot_dir / f"frame_{k:06d}.png"
                renderer.save_frame(str(frame_path))
        if text_renderer is not None and (args.text_every <= 1 or k % args.text_every == 0):
            header_lines = []
            if args.text_stats:
                offroad = float(result.info["offroad"].float().mean().item())
                collision = float(result.info["collision"].float().mean().item())
                active = state.active.float()
                active_count = float(active.sum().item())
                mean_speed = float((state.speed * active).sum().item() / max(active_count, 1.0))
                yield_count = None
                if hasattr(sim.policy, "should_yield"):
                    should_yield = sim.policy.should_yield(state)
                    yield_count = float(should_yield.float().sum().item())
                header = (
                    f"step={k} mean_reward={result.reward.mean().item():.3f} "
                    f"mean_speed={mean_speed:.2f} offroad={offroad:.2f} "
                    f"collision={collision:.2f} active={int(active_count)}"
                )
                if yield_count is not None:
                    header = f"{header} yield={int(yield_count)}"
                header_lines.append(header)
            if args.text_bounds:
                actor = text_renderer.follow_actor
                if actor is None:
                    actor = args.obs_actor
                min_x, max_x, min_y, max_y = text_renderer.bounds_for_state(state, actor)
                header_lines.append(f"bounds=({min_x:.1f},{max_x:.1f},{min_y:.1f},{max_y:.1f})")
            if args.text_legend and not legend_shown:
                header_lines.insert(0, text_renderer.legend())
                legend_shown = True
            header = "\n".join(header_lines) if header_lines else None
            text = text_renderer.render(
                state,
                actor=args.obs_actor,
                clear=not args.text_no_clear,
                header=header,
                collision_mask=result.info["collision"],
                offroad_mask=result.info["offroad"],
            )
            last_text = text
            print(text, flush=True)
            if text_snapshot_dir is not None and (
                args.text_snapshot_every <= 1 or k % args.text_snapshot_every == 0
            ):
                text_path = text_snapshot_dir / f"text_{k:06d}.txt"
                with open(text_path, "w", encoding="utf-8") as handle:
                    handle.write(text)
        if args.obs_stats and (args.obs_stats_every <= 1 or k % args.obs_stats_every == 0):
            obs = result.obs
            obs_actor = args.obs_actor
            if obs_actor is not None and 0 <= obs_actor < obs.shape[1]:
                obs_sample = obs[0, obs_actor]
                actor_label = f" actor={obs_actor}"
            else:
                obs_sample = obs[0]
                actor_label = ""
            obs_sample = obs_sample.detach().cpu()
            mean = float(obs_sample.mean().item())
            min_val = float(obs_sample.min().item())
            max_val = float(obs_sample.max().item())
            print(
                f"obs_stats step={k}{actor_label} mean={mean:.3f} min={min_val:.3f} "
                f"max={max_val:.3f}"
            )
        if args.action_stats and (args.action_stats_every <= 1 or k % args.action_stats_every == 0):
            active = state.active.float()
            active_count = float(active.sum().item())
            accel = result.action.accel
            steer = result.action.steer
            mean_accel = float((accel * active).sum().item() / max(active_count, 1.0))
            mean_steer = float((steer * active).sum().item() / max(active_count, 1.0))
            min_accel = float(accel.min().item())
            max_accel = float(accel.max().item())
            min_steer = float(steer.min().item())
            max_steer = float(steer.max().item())
            print(
                f"action_stats step={k} mean_accel={mean_accel:.3f} mean_steer={mean_steer:.3f} "
                f"min_accel={min_accel:.3f} max_accel={max_accel:.3f} "
                f"min_steer={min_steer:.3f} max_steer={max_steer:.3f}"
            )
        if dump_handle is not None and (args.dump_every <= 1 or k % args.dump_every == 0):
            record = {
                "step": k,
                "episode_step": episode_steps,
                "pos": state.pos[0].detach().cpu().tolist(),
                "heading": state.heading[0].detach().cpu().tolist(),
                "speed": state.speed[0].detach().cpu().tolist(),
                "active": state.active[0].detach().cpu().tolist(),
                "reward": result.reward[0].detach().cpu().tolist(),
                "offroad": result.info["offroad"][0].detach().cpu().tolist(),
                "collision": result.info["collision"][0].detach().cpu().tolist(),
            }
            dump_handle.write(json.dumps(record) + "\n")
            dump_handle.flush()
        if dump_obs_handle is not None and (
            args.dump_obs_every <= 1 or k % args.dump_obs_every == 0
        ):
            obs = result.obs.detach().cpu()
            obs_actor = args.dump_obs_actor
            if obs_actor is None:
                obs_actor = args.obs_actor
            if obs_actor is not None and 0 <= obs_actor < obs.shape[1]:
                obs_payload = obs[0, obs_actor].tolist()
            else:
                obs_payload = obs[0].tolist()
            record = {
                "step": k,
                "episode_step": episode_steps,
                "obs": obs_payload,
            }
            dump_obs_handle.write(json.dumps(record) + "\n")
            dump_obs_handle.flush()
        if trajectory_writer is not None and (
            args.trajectory_every <= 1 or k % args.trajectory_every == 0
        ):
            actor = trajectory_actor
            if actor is None:
                actor = args.obs_actor if args.obs_actor is not None else 0
            if 0 <= actor < state.pos.shape[1]:
                row = [
                    k,
                    episode_steps,
                    actor,
                    float(state.pos[0, actor, 0].item()),
                    float(state.pos[0, actor, 1].item()),
                    float(state.heading[0, actor].item()),
                    float(state.speed[0, actor].item()),
                    bool(state.active[0, actor].item()),
                    float(result.info["offroad"][0, actor].item()),
                    float(result.info["collision"][0, actor].item()),
                ]
                trajectory_writer.writerow(row)
        if action_writer is not None and (args.action_every <= 1 or k % args.action_every == 0):
            active_mask = state.active[0]
            for actor in _iter_actors(
                args.action_actor, state.pos.shape[1], active_mask, args.action_only_active
            ):
                row = [
                    k,
                    episode_steps,
                    actor,
                    float(result.action.accel[0, actor].item()),
                    float(result.action.steer[0, actor].item()),
                    bool(state.active[0, actor].item()),
                ]
                action_writer.writerow(row)
        if state_writer is not None and (args.state_every <= 1 or k % args.state_every == 0):
            active_mask = state.active[0]
            for actor in _iter_actors(
                args.state_actor, state.pos.shape[1], active_mask, args.state_only_active
            ):
                row = [
                    k,
                    episode_steps,
                    actor,
                    float(state.pos[0, actor, 0].item()),
                    float(state.pos[0, actor, 1].item()),
                    float(state.heading[0, actor].item()),
                    float(state.speed[0, actor].item()),
                    bool(state.active[0, actor].item()),
                ]
                state_writer.writerow(row)
        if reward_writer is not None and (args.reward_every <= 1 or k % args.reward_every == 0):
            if not reward_keys:
                reward_keys.extend(sorted(result.info.keys()))
                if not reward_header_written[0]:
                    reward_writer.writerow(
                        ["step", "episode_step", "actor", "reward", *reward_keys]
                    )
                    reward_header_written[0] = True

            def info_value(val: torch.Tensor, actor: int) -> float:
                if val.ndim == 0:
                    return float(val.item())
                if val.ndim == 1:
                    return float(val[0].item())
                return float(val[0, actor].item())

            active_mask = state.active[0]
            for actor in _iter_actors(
                args.reward_actor, state.pos.shape[1], active_mask, args.reward_only_active
            ):
                row = [k, episode_steps, actor, float(result.reward[0, actor].item())]
                row.extend(info_value(result.info[key], actor) for key in reward_keys)
                reward_writer.writerow(row)
        if obs_writer is not None and (args.obs_csv_every <= 1 or k % args.obs_csv_every == 0):
            obs = result.obs.detach().cpu()
            obs_actor = args.obs_csv_actor
            if obs_actor is None:
                obs_actor = args.obs_actor
            actors = _actor_list(obs_actor, obs.shape[1])
            if obs_flat and obs_header_written is not None and not obs_header_written[0]:
                obs_dim = obs.shape[-1]
                header = ["step", "episode_step", "actor", "active"] + [
                    f"obs_{i}" for i in range(obs_dim)
                ]
                obs_writer.writerow(header)
                obs_header_written[0] = True
            for actor in actors:
                obs_vec = obs[0, actor].tolist()
                row = [k, episode_steps, actor, bool(state.active[0, actor].item())]
                if obs_flat:
                    row.extend(float(val) for val in obs_vec)
                else:
                    row.append(json.dumps(obs_vec))
                obs_writer.writerow(row)
        if metrics_writer is not None and (args.metrics_every <= 1 or k % args.metrics_every == 0):
            offroad = float(result.info["offroad"].float().mean().item())
            collision = float(result.info["collision"].float().mean().item())
            active = state.active.float()
            active_count = float(active.sum().item())
            mean_speed = float((state.speed * active).sum().item() / max(active_count, 1.0))
            metrics_writer.writerow(
                [
                    k,
                    episode_steps,
                    float(result.reward.mean().item()),
                    offroad,
                    collision,
                    mean_speed,
                    active_count,
                ]
            )
        if obs_summary is not None:
            obs = result.obs
            actor = args.obs_summary_actor
            if actor is not None and 0 <= actor < obs.shape[1]:
                obs_sample = obs[0, actor]
                obs_summary.update(obs_sample.detach())
            else:
                obs_summary.update(obs[0].reshape(-1, obs.shape[-1]).detach())
        episode_steps += 1
        offroad_mask = result.info["offroad"].bool()
        collision_mask = result.info["collision"].bool()
        if args.stop_on_offroad and bool(offroad_mask.any().item()):
            print("Stopping: offroad detected.")
            return state, False, episode_steps, stats, last_text
        if args.stop_on_collision and bool(collision_mask.any().item()):
            print("Stopping: collision detected.")
            return state, False, episode_steps, stats, last_text
        reset_mask = torch.zeros_like(offroad_mask)
        if args.reset_on_offroad:
            reset_mask = reset_mask | offroad_mask
        if args.reset_on_collision:
            reset_mask = reset_mask | collision_mask
        if args.auto_reset and reset_mask.any():
            state = _reset_mask(sim, state, reset_mask)
            state = _apply_active_vehicles(state, args.active_vehicles)
            if reset_stats is not None:
                if args.reset_on_offroad:
                    reset_stats.offroad += int(offroad_mask.sum().item())
                if args.reset_on_collision:
                    reset_stats.collision += int(collision_mask.sum().item())
            if bool(reset_mask.all().item()):
                episode_steps = 0
        if args.max_episode_steps and episode_steps >= args.max_episode_steps:
            state = _reset_mask(sim, state, None)
            state = _apply_active_vehicles(state, args.active_vehicles)
            if reset_stats is not None:
                reset_stats.max_steps += 1
            episode_steps = 0
        if debug and renderer is None:
            print(summarize(k, result.reward, state.speed))
        if args.step_sleep > 0:
            time.sleep(args.step_sleep)
    return state, True, episode_steps, stats, last_text


def interactive_loop(
    session: InteractiveSession,
    config: SimulationConfig,
    args: argparse.Namespace,
    make_policy,
    build_session,
    dump_handle: TextIO | None,
    dump_obs_handle: TextIO | None,
    action_writer: csv.writer | None,
    state_writer: csv.writer | None,
    reward_writer: csv.writer | None,
    reward_keys: list[str],
    reward_header_written: list[bool] | None,
    obs_writer: csv.writer | None,
    obs_header_written: list[bool] | None,
    obs_flat: bool,
    metrics_writer: csv.writer | None,
) -> None:
    print(
        "Interactive CLI. Commands: step [n], run [n], reset, stats, probe, seed <n>, "
        "policy <name>, scenario <name>, map <name>, quit"
    )
    step_counter = 0
    episode_steps = 0

    def make_scenario(name: str) -> VehicleState:
        if name == "random":
            return session.sim.reset()
        if name not in {"merge", "four_way", "ring", "outbound"}:
            raise ValueError(f"Unknown scenario: {name}")
        if not isinstance(session.road_map, RoundaboutMap):
            raise ValueError("Scenarios are only supported on roundabout maps.")
        return _scenario_state(
            config,
            session.road_map,
            name,
            session.sim.device,
            session.sim._generator,
            args.batch,
            args.vehicles,
        )

    while True:
        try:
            raw = input("sim> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("")
            break
        if not raw:
            continue
        parts = raw.split()
        cmd = parts[0].lower()
        arg = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1

        if cmd in {"q", "quit", "exit"}:
            break
        if cmd == "reset":
            session.state = session.sim.reset()
            session.state = _apply_active_vehicles(session.state, args.active_vehicles)
            step_counter = 0
            episode_steps = 0
            print("State reset.")
            continue
        if cmd == "seed":
            if len(parts) < 2 or not parts[1].lstrip("-").isdigit():
                print("Usage: seed <int>")
                continue
            seed = int(parts[1])
            config.seed = seed
            session.sim._generator.manual_seed(seed)
            print(f"Seed set to {seed}.")
            continue
        if cmd == "map":
            if len(parts) < 2:
                print("Usage: map <straight|circle|oval|roundabout>")
                continue
            name = parts[1]
            if name not in {"straight", "circle", "oval", "roundabout"}:
                print(f"Unknown map: {name}")
                continue
            if session.renderer is not None:
                session.renderer.close()
            session = build_session(name, session.policy_name, session.scenario_name)
            step_counter = 0
            episode_steps = 0
            print(f"Map set to {name}.")
            continue
        if cmd == "stats":
            print(
                summarize(step_counter, torch.zeros_like(session.state.speed), session.state.speed)
            )
            continue
        if cmd == "policy":
            if len(parts) < 2:
                print("Usage: policy <constant|yield|lane-keep|random|brake|coast>")
                continue
            name = parts[1]
            try:
                session.sim.policy = make_policy(session.road_map, name)
                session.policy_name = name
                print(f"Policy set to {name}.")
            except ValueError as exc:
                print(exc)
            continue
        if cmd == "scenario":
            if len(parts) < 2:
                print("Usage: scenario <random|merge|four_way|ring|outbound>")
                continue
            name = parts[1]
            try:
                session.state = make_scenario(name)
                session.state = _apply_active_vehicles(session.state, args.active_vehicles)
                session.scenario_name = name
                step_counter = 0
                episode_steps = 0
                print(f"Scenario set to {name}.")
            except ValueError as exc:
                print(exc)
            continue
        if cmd == "probe":
            if len(parts) >= 3 and parts[1] == "actor":
                idx = int(parts[2])
                pos = session.state.pos[:, idx : idx + 1]
            elif len(parts) >= 3:
                x = float(parts[1])
                y = float(parts[2])
                pos = torch.tensor([[[x, y]]], device=session.state.pos.device)
            else:
                print("Usage: probe actor <i> | probe <x> <y>")
                continue
            dl, dr = session.road_map.distance_to_boundaries(pos)
            segment = session.road_map.segment_id(pos)
            s_coord = session.road_map.s_coordinate(pos)
            lane_heading = session.road_map.lane_heading(pos)
            curvature = session.road_map.curvature_at_s(s_coord, segment)
            print(
                "probe",
                f"pos=({float(pos[0, 0, 0]):.2f},{float(pos[0, 0, 1]):.2f})",
                f"s={float(s_coord[0, 0]):.2f}",
                f"segment={int(segment[0, 0])}",
                f"lane_heading={float(lane_heading[0, 0]):.2f}",
                f"curvature={float(curvature[0, 0]):.3f}",
                f"dl={float(dl[0, 0]):.2f}",
                f"dr={float(dr[0, 0]):.2f}",
            )
            continue
        if cmd in {"step", "run"}:
            session.state, ok, episode_steps, _, _ = run_steps(
                session.sim,
                session.state,
                arg,
                session.renderer,
                args.debug,
                session.text_renderer,
                args,
                episode_steps,
                dump_handle,
                dump_obs_handle,
                None,
                None,
                None,
                None,
                action_writer,
                state_writer,
                reward_writer,
                reward_keys,
                reward_header_written,
                obs_writer,
                obs_header_written,
                obs_flat,
                None,
                None,
                False,
                None,
                metrics_writer,
                time.time(),
                None,
            )
            step_counter += arg
            if not ok:
                break
            continue
        print("Unknown command.")


def main() -> None:
    parser = argparse.ArgumentParser(description="PPO Driving Simulator")
    parser.add_argument(
        "--map", default="straight", choices=["straight", "circle", "oval", "roundabout"]
    )
    parser.add_argument("--obs-type", default="feature", choices=["feature", "ray"])
    parser.add_argument("--num-rays", type=int, default=9)
    parser.add_argument("--ray-fov", type=float, default=3.14159)
    parser.add_argument("--ray-range", type=float, default=50.0)
    parser.add_argument("--render-obs", action="store_true")
    parser.add_argument("--obs-actor", type=int, default=None)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--vehicles", type=int, default=8)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--dt", type=float, default=0.2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--print-config", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--render-axes", action="store_true")
    parser.add_argument("--render-ids", action="store_true")
    parser.add_argument("--render-hud", action="store_true")
    parser.add_argument("--render-width", type=int, default=None)
    parser.add_argument("--render-height", type=int, default=None)
    parser.add_argument("--render-zoom", type=float, default=1.0)
    parser.add_argument("--render-follow", action="store_true")
    parser.add_argument("--render-follow-actor", type=int, default=None)
    parser.add_argument("--render-centerline", action="store_true")
    parser.add_argument("--render-centerline-samples", type=int, default=200)
    parser.add_argument("--render-highlight-actor", type=int, default=None)
    parser.add_argument("--render-trails", action="store_true")
    parser.add_argument("--render-trail-length", type=int, default=60)
    parser.add_argument("--render-trail-actor", type=int, default=None)
    parser.add_argument("--render-trail-all", action="store_true")
    parser.add_argument("--render-inactive", action="store_true")
    parser.add_argument(
        "--no-render-highlight-collision", dest="render_highlight_collision", action="store_false"
    )
    parser.add_argument(
        "--no-render-highlight-offroad", dest="render_highlight_offroad", action="store_false"
    )
    parser.add_argument("--render-velocity", action="store_true")
    parser.add_argument("--render-velocity-scale", type=float, default=0.5)
    parser.add_argument("--render-every", type=int, default=1)
    parser.add_argument("--render-snapshot", default=None)
    parser.add_argument("--render-snapshot-dir", default=None)
    parser.add_argument("--render-snapshot-every", type=int, default=50)
    parser.add_argument("--text-render", action="store_true")
    parser.add_argument("--text-width", type=int, default=80)
    parser.add_argument("--text-height", type=int, default=40)
    parser.add_argument("--text-no-clear", action="store_true")
    parser.add_argument("--text-centerline", action="store_true")
    parser.add_argument("--text-centerline-eps", type=float, default=0.25)
    parser.add_argument("--text-every", type=int, default=1)
    parser.add_argument("--text-stats", action="store_true")
    parser.add_argument("--text-legend", action="store_true")
    parser.add_argument("--text-follow", action="store_true")
    parser.add_argument("--text-follow-actor", type=int, default=None)
    parser.add_argument("--text-follow-margin", type=float, default=20.0)
    parser.add_argument("--text-axes", action="store_true")
    parser.add_argument("--text-ids", action="store_true")
    parser.add_argument("--text-grid", action="store_true")
    parser.add_argument("--text-grid-step", type=int, default=5)
    parser.add_argument("--text-grid-char", default=",")
    parser.add_argument(
        "--no-text-highlight-collision", dest="text_highlight_collision", action="store_false"
    )
    parser.add_argument(
        "--no-text-highlight-offroad", dest="text_highlight_offroad", action="store_false"
    )
    parser.add_argument("--text-bounds", action="store_true")
    parser.add_argument("--text-snapshot", default=None)
    parser.add_argument("--text-snapshot-dir", default=None)
    parser.add_argument("--text-snapshot-every", type=int, default=50)
    parser.add_argument("--dump-state", default=None)
    parser.add_argument("--dump-every", type=int, default=1)
    parser.add_argument("--dump-obs", default=None)
    parser.add_argument("--dump-obs-every", type=int, default=1)
    parser.add_argument("--dump-obs-actor", type=int, default=None)
    parser.add_argument("--auto-reset", action="store_true")
    parser.add_argument("--no-reset-on-offroad", dest="reset_on_offroad", action="store_false")
    parser.add_argument("--no-reset-on-collision", dest="reset_on_collision", action="store_false")
    parser.add_argument("--stop-on-offroad", action="store_true")
    parser.add_argument("--stop-on-collision", action="store_true")
    parser.add_argument("--stop-on-nan", action="store_true")
    parser.add_argument("--max-runtime-seconds", type=float, default=0.0)
    parser.add_argument("--active-vehicles", type=int, default=None)
    parser.add_argument("--max-episode-steps", type=int, default=0)
    parser.add_argument("--obs-stats", action="store_true")
    parser.add_argument("--obs-stats-every", type=int, default=1)
    parser.add_argument("--obs-summary-json", default=None)
    parser.add_argument("--obs-summary-actor", type=int, default=None)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--no-summary", dest="summary", action="store_false")
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--reward-breakdown", action="store_true")
    parser.add_argument("--reward-breakdown-json", default=None)
    parser.add_argument("--trajectory-csv", default=None)
    parser.add_argument("--trajectory-every", type=int, default=1)
    parser.add_argument("--trajectory-actor", type=int, default=None)
    parser.add_argument("--action-csv", default=None)
    parser.add_argument("--action-every", type=int, default=1)
    parser.add_argument("--action-actor", type=int, default=None)
    parser.add_argument("--action-only-active", action="store_true")
    parser.add_argument("--state-csv", default=None)
    parser.add_argument("--state-every", type=int, default=1)
    parser.add_argument("--state-actor", type=int, default=None)
    parser.add_argument("--state-only-active", action="store_true")
    parser.add_argument("--reward-csv", default=None)
    parser.add_argument("--reward-every", type=int, default=1)
    parser.add_argument("--reward-actor", type=int, default=None)
    parser.add_argument("--reward-only-active", action="store_true")
    parser.add_argument("--obs-csv", default=None)
    parser.add_argument("--obs-csv-every", type=int, default=1)
    parser.add_argument("--obs-csv-actor", type=int, default=None)
    parser.add_argument("--obs-csv-flat", action="store_true")
    parser.add_argument("--metrics-csv", default=None)
    parser.add_argument("--metrics-every", type=int, default=1)
    parser.add_argument("--action-stats", action="store_true")
    parser.add_argument("--action-stats-every", type=int, default=1)
    parser.add_argument("--reset-stats", action="store_true")
    parser.add_argument("--reset-stats-json", default=None)
    parser.add_argument("--check-nan", action="store_true")
    parser.add_argument("--load-state", default=None)
    parser.add_argument("--save-state", default=None)
    parser.add_argument(
        "--policy",
        default="constant",
        choices=["constant", "yield", "lane-keep", "random", "brake", "coast"],
    )
    parser.add_argument("--policy-noise-accel-std", type=float, default=0.0)
    parser.add_argument("--policy-noise-steer-std", type=float, default=0.0)
    parser.add_argument("--policy-noise-seed", type=int, default=None)
    parser.add_argument("--policy-seed", type=int, default=None)
    parser.add_argument("--policy-epsilon", type=float, default=0.0)
    parser.add_argument("--policy-epsilon-seed", type=int, default=None)
    parser.add_argument("--policy-brake-accel", type=float, default=-3.0)
    parser.add_argument("--yield-time", type=float, default=None)
    parser.add_argument("--yield-distance", type=float, default=None)
    parser.add_argument(
        "--scenario", default="random", choices=["random", "merge", "four_way", "ring", "outbound"]
    )
    parser.add_argument("--map-info", action="store_true")
    parser.add_argument("--map-bounds", action="store_true")
    parser.add_argument("--map-info-json", default=None)
    parser.add_argument("--map-bounds-json", default=None)
    parser.add_argument("--map-centerline-csv", default=None)
    parser.add_argument("--map-centerline-json", default=None)
    parser.add_argument("--map-centerline-samples", type=int, default=200)
    parser.add_argument("--target-speed", type=float, default=8.0)
    parser.add_argument(
        "--reward-mode",
        default="baseline",
        choices=["baseline", "sackmann_single", "sackmann_multi"],
    )
    parser.add_argument("--min-accel", type=float, default=None)
    parser.add_argument("--max-accel", type=float, default=None)
    parser.add_argument("--max-steer", type=float, default=None)
    parser.add_argument("--min-speed", type=float, default=None)
    parser.add_argument("--max-speed", type=float, default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--step-sleep", type=float, default=0.0)
    parser.set_defaults(
        summary=True,
        reset_on_offroad=True,
        reset_on_collision=True,
        render_highlight_collision=True,
        render_highlight_offroad=True,
        text_highlight_collision=True,
        text_highlight_offroad=True,
    )

    defaults = {action.dest: action.default for action in parser._actions}
    args = parser.parse_args()

    args.render_every = max(1, int(args.render_every))
    args.render_snapshot_every = max(1, int(args.render_snapshot_every))
    args.text_snapshot_every = max(1, int(args.text_snapshot_every))
    args.trajectory_every = max(1, int(args.trajectory_every))
    args.action_every = max(1, int(args.action_every))
    args.state_every = max(1, int(args.state_every))
    args.reward_every = max(1, int(args.reward_every))
    args.obs_csv_every = max(1, int(args.obs_csv_every))
    args.metrics_every = max(1, int(args.metrics_every))
    args.action_stats_every = max(1, int(args.action_stats_every))
    args.step_sleep = max(0.0, float(args.step_sleep))
    args.policy_epsilon = max(0.0, min(1.0, float(args.policy_epsilon)))
    args.map_centerline_samples = max(2, int(args.map_centerline_samples))
    if args.max_runtime_seconds <= 0:
        args.max_runtime_seconds = None
    if args.reward_breakdown_json:
        args.reward_breakdown = True
    if args.reset_stats_json:
        args.reset_stats = True

    config = SimulationConfig()
    if args.config:
        apply_config(config, load_yaml_config(args.config))
    if config.preferences.enabled:
        config.observation.include_preferences = config.preferences.include_in_obs

    if args.dt != defaults["dt"]:
        config.dt = args.dt
    if args.batch != defaults["batch"]:
        config.batch_size = args.batch
    if args.vehicles != defaults["vehicles"]:
        config.num_vehicles = args.vehicles
    if args.device != defaults["device"]:
        config.device = args.device
    if args.seed != defaults["seed"]:
        config.seed = args.seed
    if args.obs_type != defaults["obs_type"]:
        config.observation_type = args.obs_type
    if args.num_rays != defaults["num_rays"]:
        config.ray_observation.num_rays = args.num_rays
    if args.ray_fov != defaults["ray_fov"]:
        config.ray_observation.fov = args.ray_fov
    if args.ray_range != defaults["ray_range"]:
        config.ray_observation.max_range = args.ray_range

    if args.target_speed != defaults["target_speed"]:
        config.reward.target_speed = args.target_speed
    if args.reward_mode != defaults["reward_mode"]:
        config.reward.mode = args.reward_mode
    if args.min_accel is not None:
        config.limits.min_accel = args.min_accel
    if args.max_accel is not None:
        config.limits.max_accel = args.max_accel
    if args.max_steer is not None:
        config.limits.max_steer = args.max_steer
    if args.min_speed is not None:
        config.limits.min_speed = args.min_speed
    if args.max_speed is not None:
        config.limits.max_speed = args.max_speed

    if args.print_config:
        print(json.dumps(config_to_dict(config), indent=2))
        return

    yield_time = config.reward.time_gap_min if args.yield_time is None else float(args.yield_time)
    yield_distance = (
        config.reward.distance_min if args.yield_distance is None else float(args.yield_distance)
    )

    policy_generator = None
    if args.policy_seed is not None:
        policy_generator = torch.Generator(device=config.device)
        policy_generator.manual_seed(args.policy_seed)
    noise_generator = None
    if args.policy_noise_seed is not None:
        noise_generator = torch.Generator(device=config.device)
        noise_generator.manual_seed(args.policy_noise_seed)
    epsilon_generator = policy_generator
    if args.policy_epsilon_seed is not None:
        epsilon_generator = torch.Generator(device=config.device)
        epsilon_generator.manual_seed(args.policy_epsilon_seed)

    if args.text_follow_actor is not None:
        args.text_follow = True
    follow_actor = None
    if args.text_follow:
        follow_actor = args.text_follow_actor
        if follow_actor is None:
            follow_actor = args.obs_actor if args.obs_actor is not None else 0

    if args.render_follow_actor is not None:
        args.render_follow = True
    render_follow_actor = None
    if args.render_follow:
        render_follow_actor = args.render_follow_actor
        if render_follow_actor is None:
            render_follow_actor = args.obs_actor if args.obs_actor is not None else 0
    highlight_actor = args.render_highlight_actor
    if highlight_actor is None:
        if args.render_obs and args.obs_actor is not None:
            highlight_actor = args.obs_actor
        elif render_follow_actor is not None:
            highlight_actor = render_follow_actor

    def make_policy(road_map: BaseMap, name: str):
        if name == "yield":
            policy = RoundaboutYieldPolicy(
                road_map,
                target_speed=args.target_speed,
                yield_time=yield_time,
                yield_distance=yield_distance,
            )
        elif name == "lane-keep":
            policy = LaneKeepPolicy(road_map, target_speed=args.target_speed)
        elif name == "constant":
            policy = ConstantSpeedPolicy(road_map, target_speed=args.target_speed)
        elif name == "random":
            policy = RandomPolicy(config.limits, generator=policy_generator)
        elif name == "brake":
            policy = BrakePolicy(brake_accel=args.policy_brake_accel)
        elif name == "coast":
            policy = CoastPolicy()
        else:
            raise ValueError(f"Unknown policy: {name}")
        if args.policy_epsilon > 0.0:
            policy = EpsilonRandomPolicyWrapper(
                policy,
                config.limits,
                epsilon=args.policy_epsilon,
                generator=epsilon_generator,
            )
        if args.policy_noise_accel_std > 0.0 or args.policy_noise_steer_std > 0.0:
            policy = NoisyPolicyWrapper(
                policy,
                accel_std=args.policy_noise_accel_std,
                steer_std=args.policy_noise_steer_std,
                generator=noise_generator,
            )
        return policy

    def make_renderer(road_map: BaseMap) -> PygameRenderer | None:
        if not args.render:
            return None
        if args.render_obs and args.obs_actor is None:
            raise ValueError("--render-obs requires --obs-actor to select a single actor.")
        if args.render_obs and args.obs_type != "ray":
            raise ValueError("--render-obs is only supported with --obs-type ray.")
        window_size = (900, 900)
        if args.render_width is not None or args.render_height is not None:
            width = args.render_width or window_size[0]
            height = args.render_height or window_size[1]
            window_size = (width, height)
        return PygameRenderer(
            road_map,
            window_size=window_size,
            fps=args.fps,
            show_observation=args.render_obs,
            obs_actor=args.obs_actor,
            ray_config=config.ray_observation if args.obs_type == "ray" else None,
            show_axes=args.render_axes,
            show_ids=args.render_ids,
            show_trails=args.render_trails,
            trail_length=args.render_trail_length,
            trail_actor=args.render_trail_actor,
            trail_all=args.render_trail_all,
            follow_actor=render_follow_actor,
            zoom=args.render_zoom,
            show_velocity=args.render_velocity,
            velocity_scale=args.render_velocity_scale,
            show_inactive=args.render_inactive,
            highlight_collision=args.render_highlight_collision,
            highlight_offroad=args.render_highlight_offroad,
            show_centerline=args.render_centerline,
            centerline_samples=args.render_centerline_samples,
            highlight_actor=highlight_actor,
        )

    def make_text_renderer(road_map: BaseMap) -> TextRenderer | None:
        if not args.text_render:
            return None
        return TextRenderer(
            road_map,
            width=args.text_width,
            height=args.text_height,
            show_centerline=args.text_centerline,
            centerline_eps=args.text_centerline_eps,
            follow_actor=follow_actor,
            follow_margin=args.text_follow_margin,
            show_axes=args.text_axes,
            show_ids=args.text_ids,
            show_grid=args.text_grid,
            grid_step=args.text_grid_step,
            grid_char=args.text_grid_char,
            highlight_collision=args.text_highlight_collision,
            highlight_offroad=args.text_highlight_offroad,
        )

    def build_session(map_name: str, policy_name: str, scenario_name: str) -> InteractiveSession:
        road_map = build_map(map_name, config)
        policy = make_policy(road_map, policy_name)
        reward_fn = RewardFunction(config.reward, road_map, config.geometry)
        sim = Simulator(config, road_map, policy, reward_fn)

        def scenario_factory(name: str) -> VehicleState:
            if name == "random":
                return sim.reset()
            if name not in {"merge", "four_way", "ring", "outbound"}:
                raise ValueError(f"Unknown scenario: {name}")
            if not isinstance(road_map, RoundaboutMap):
                raise ValueError("Scenarios are only supported on roundabout maps.")
            return _scenario_state(
                config,
                road_map,
                name,
                sim.device,
                sim._generator,
                args.batch,
                args.vehicles,
            )

        state = scenario_factory(scenario_name)
        state = _apply_active_vehicles(state, args.active_vehicles)
        renderer = make_renderer(road_map)
        text_renderer = make_text_renderer(road_map)
        return InteractiveSession(
            map_name=map_name,
            policy_name=policy_name,
            scenario_name=scenario_name,
            sim=sim,
            road_map=road_map,
            state=state,
            renderer=renderer,
            text_renderer=text_renderer,
        )

    if (
        args.map_info
        or args.map_bounds
        or args.map_info_json
        or args.map_bounds_json
        or args.map_centerline_csv
        or args.map_centerline_json
    ):
        road_map = build_map(args.map, config)
        if args.map_info:
            _print_map_info(road_map)
        if args.map_bounds:
            _print_map_bounds(road_map)
        if args.map_info_json:
            _write_json(_map_info_dict(road_map), args.map_info_json)
        if args.map_bounds_json:
            _write_json(_map_bounds_dict(road_map), args.map_bounds_json)
        if args.map_centerline_csv:
            with open(args.map_centerline_csv, "w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["path", "index", "x", "y"])
                for path_idx, path in enumerate(
                    road_map.centerline_paths(args.map_centerline_samples)
                ):
                    for idx, (x, y) in enumerate(path.tolist()):
                        writer.writerow([path_idx, idx, x, y])
        if args.map_centerline_json:
            payload = [
                path.tolist() for path in road_map.centerline_paths(args.map_centerline_samples)
            ]
            _write_json(payload, args.map_centerline_json)
        return

    dump_handle = None
    dump_obs_handle = None
    trajectory_writer = None
    stack = contextlib.ExitStack()
    if args.dump_state:
        dump_handle = stack.enter_context(
            open(args.dump_state, "a", encoding="utf-8")  # noqa: SIM115
        )
    if args.dump_obs:
        dump_obs_handle = stack.enter_context(
            open(args.dump_obs, "a", encoding="utf-8")  # noqa: SIM115
        )
    if args.trajectory_csv:
        traj_handle = stack.enter_context(
            open(args.trajectory_csv, "a", encoding="utf-8", newline="")  # noqa: SIM115
        )
        trajectory_writer = csv.writer(traj_handle)
        if traj_handle.tell() == 0:
            trajectory_writer.writerow(
                [
                    "step",
                    "episode_step",
                    "actor",
                    "x",
                    "y",
                    "heading",
                    "speed",
                    "active",
                    "offroad",
                    "collision",
                ]
            )
    metrics_writer = None
    if args.metrics_csv:
        metrics_handle = stack.enter_context(
            open(args.metrics_csv, "a", encoding="utf-8", newline="")  # noqa: SIM115
        )
        metrics_writer = csv.writer(metrics_handle)
        if metrics_handle.tell() == 0:
            metrics_writer.writerow(
                [
                    "step",
                    "episode_step",
                    "mean_reward",
                    "offroad_rate",
                    "collision_rate",
                    "mean_speed",
                    "active_count",
                ]
            )
    action_writer = None
    if args.action_csv:
        action_handle = stack.enter_context(
            open(args.action_csv, "a", encoding="utf-8", newline="")  # noqa: SIM115
        )
        action_writer = csv.writer(action_handle)
        if action_handle.tell() == 0:
            action_writer.writerow(["step", "episode_step", "actor", "accel", "steer", "active"])
    state_writer = None
    if args.state_csv:
        state_handle = stack.enter_context(
            open(args.state_csv, "a", encoding="utf-8", newline="")  # noqa: SIM115
        )
        state_writer = csv.writer(state_handle)
        if state_handle.tell() == 0:
            state_writer.writerow(
                ["step", "episode_step", "actor", "x", "y", "heading", "speed", "active"]
            )
    reward_writer = None
    reward_keys: list[str] = []
    reward_header_written: list[bool] | None = None
    if args.reward_csv:
        reward_handle = stack.enter_context(
            open(args.reward_csv, "a", encoding="utf-8", newline="")  # noqa: SIM115
        )
        reward_writer = csv.writer(reward_handle)
        reward_header_written = [reward_handle.tell() != 0]

    obs_writer = None
    obs_header_written: list[bool] | None = None
    if args.obs_csv:
        obs_handle = stack.enter_context(
            open(args.obs_csv, "a", encoding="utf-8", newline="")  # noqa: SIM115
        )
        obs_writer = csv.writer(obs_handle)
        if args.obs_csv_flat:
            obs_header_written = [obs_handle.tell() != 0]
        else:
            if obs_handle.tell() == 0:
                obs_writer.writerow(["step", "episode_step", "actor", "active", "obs"])
            obs_header_written = [True]

    render_snapshot_dir = None
    if args.render_snapshot_dir:
        render_snapshot_dir = Path(args.render_snapshot_dir)
        render_snapshot_dir.mkdir(parents=True, exist_ok=True)
    text_snapshot_dir = None
    if args.text_snapshot_dir:
        text_snapshot_dir = Path(args.text_snapshot_dir)
        text_snapshot_dir.mkdir(parents=True, exist_ok=True)

    obs_summary = ObsSummary() if args.obs_summary_json else None
    include_breakdown = bool(args.reward_breakdown or args.reward_breakdown_json)
    reset_stats = ResetStats() if args.reset_stats or args.reset_stats_json else None

    session = build_session(args.map, args.policy, args.scenario)
    if args.load_state:
        session.state = _load_state(args.load_state, session.sim.device)
        session.state = _apply_active_vehicles(session.state, args.active_vehicles)
        session.scenario_name = "loaded"

    if args.interactive:
        try:
            interactive_loop(
                session,
                config,
                args,
                make_policy,
                build_session,
                dump_handle,
                dump_obs_handle,
                action_writer,
                state_writer,
                reward_writer,
                reward_keys,
                reward_header_written,
                obs_writer,
                obs_header_written,
                args.obs_csv_flat,
                metrics_writer,
            )
        finally:
            if session.renderer is not None:
                session.renderer.close()
            stack.close()
        return

    stats = SummaryStats() if args.summary or args.summary_json else None
    final_state = session.state
    start_time = time.time()
    try:
        final_state, ok, _, stats, last_text = run_steps(
            session.sim,
            session.state,
            args.steps,
            session.renderer,
            args.debug,
            session.text_renderer,
            args,
            0,
            dump_handle,
            dump_obs_handle,
            stats,
            obs_summary,
            trajectory_writer,
            args.trajectory_actor,
            action_writer,
            state_writer,
            reward_writer,
            reward_keys,
            reward_header_written,
            obs_writer,
            obs_header_written,
            args.obs_csv_flat,
            render_snapshot_dir,
            text_snapshot_dir,
            include_breakdown,
            reset_stats,
            metrics_writer,
            start_time,
            args.max_runtime_seconds,
        )
        if session.renderer is not None and args.render_snapshot:
            session.renderer.save_frame(args.render_snapshot)
        if args.text_snapshot and last_text is not None:
            with open(args.text_snapshot, "w", encoding="utf-8") as handle:
                handle.write(last_text)
    finally:
        if session.renderer is not None:
            session.renderer.close()
        stack.close()
    if stats is not None:
        report = _summary_report(stats)
        if report and args.summary:
            print(
                "summary",
                f"mean_reward={report['mean_reward']:.3f}",
                f"offroad_rate={report['offroad_rate']:.3f}",
                f"collision_rate={report['collision_rate']:.3f}",
                f"mean_speed={report['mean_speed']:.2f}",
                f"mean_active={report['mean_active']:.1f}",
            )
            if args.reward_breakdown and "reward_breakdown" in report:
                for key, value in sorted(report["reward_breakdown"].items()):
                    print(f"reward_{key}={value:.4f}")
        if report and args.summary_json:
            with open(args.summary_json, "w", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2)
        if report and args.reward_breakdown_json:
            with open(args.reward_breakdown_json, "w", encoding="utf-8") as handle:
                json.dump(report.get("reward_breakdown", {}), handle, indent=2)
    if obs_summary is not None and args.obs_summary_json:
        with open(args.obs_summary_json, "w", encoding="utf-8") as handle:
            json.dump(obs_summary.summary(), handle, indent=2)
    if reset_stats is not None:
        if args.reset_stats:
            print(
                "reset_stats",
                f"offroad={reset_stats.offroad}",
                f"collision={reset_stats.collision}",
                f"max_steps={reset_stats.max_steps}",
            )
        if args.reset_stats_json:
            with open(args.reset_stats_json, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "offroad": reset_stats.offroad,
                        "collision": reset_stats.collision,
                        "max_steps": reset_stats.max_steps,
                    },
                    handle,
                    indent=2,
                )
    if args.save_state:
        _save_state(
            args.save_state,
            final_state,
            config,
            {"map": session.map_name, "policy": session.policy_name},
        )
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
