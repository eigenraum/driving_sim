from __future__ import annotations

import argparse
import math
import sys

import torch

from ppo_driving.core.config import SimulationConfig
from ppo_driving.core.config_loader import apply_config, load_yaml_config
from ppo_driving.core.initialization import random_state
from ppo_driving.core.maps import BaseMap, CircleMap, OvalMap, RoundaboutMap, StraightMap
from ppo_driving.core.policy import ConstantSpeedPolicy, LaneKeepPolicy, RoundaboutYieldPolicy
from ppo_driving.core.rewards import RewardFunction
from ppo_driving.core.simulator import Simulator
from ppo_driving.core.state import VehicleState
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


def summarize(step: int, reward: torch.Tensor, state_speed: torch.Tensor) -> str:
    r = reward.mean().item()
    v = state_speed.mean().item()
    return f"step={step} mean_reward={r:.3f} mean_speed={v:.2f}"


def run_steps(
    sim: Simulator,
    state,
    steps: int,
    renderer: PygameRenderer | None,
    debug: bool,
    text_renderer: TextRenderer | None,
    args: argparse.Namespace,
) -> tuple:
    for k in range(steps):
        result = sim.step(state)
        state = result.state
        if renderer is not None:
            info_text = summarize(k, result.reward, state.speed) if debug else None
            obs = None
            if renderer.show_observation:
                obs = sim.observation_model.compute(state)
            if not renderer.render(state, info_text=info_text, obs=obs):
                return state, False
        if text_renderer is not None and (args.text_every <= 1 or k % args.text_every == 0):
            header = None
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
            text = text_renderer.render(
                state,
                actor=args.obs_actor,
                clear=not args.text_no_clear,
                header=header,
            )
            print(text, flush=True)
        if debug and renderer is None:
            print(summarize(k, result.reward, state.speed))
    return state, True


def interactive_loop(
    sim: Simulator,
    state,
    renderer: PygameRenderer | None,
    debug: bool,
    text_renderer: TextRenderer | None,
    args: argparse.Namespace,
    policy_factory,
    scenario_factory,
) -> None:
    print(
        "Interactive CLI. Commands: step [n], run [n], reset, stats, probe, "
        "policy <name>, scenario <name>, quit"
    )
    step_counter = 0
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
            state = sim.reset()
            step_counter = 0
            print("State reset.")
            continue
        if cmd == "stats":
            print(summarize(step_counter, torch.zeros_like(state.speed), state.speed))
            continue
        if cmd == "policy":
            if len(parts) < 2:
                print("Usage: policy <constant|yield|lane-keep>")
                continue
            name = parts[1]
            try:
                sim.policy = policy_factory(name)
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
                state = scenario_factory(name)
                step_counter = 0
                print(f"Scenario set to {name}.")
            except ValueError as exc:
                print(exc)
            continue
        if cmd == "probe":
            if len(parts) >= 3 and parts[1] == "actor":
                idx = int(parts[2])
                pos = state.pos[:, idx : idx + 1]
            elif len(parts) >= 3:
                x = float(parts[1])
                y = float(parts[2])
                pos = torch.tensor([[[x, y]]], device=state.pos.device)
            else:
                print("Usage: probe actor <i> | probe <x> <y>")
                continue
            dl, dr = sim.road_map.distance_to_boundaries(pos)
            segment = sim.road_map.segment_id(pos)
            s_coord = sim.road_map.s_coordinate(pos)
            lane_heading = sim.road_map.lane_heading(pos)
            curvature = sim.road_map.curvature_at_s(s_coord, segment)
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
            state, ok = run_steps(sim, state, arg, renderer, debug, text_renderer, args)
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
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--text-render", action="store_true")
    parser.add_argument("--text-width", type=int, default=80)
    parser.add_argument("--text-height", type=int, default=40)
    parser.add_argument("--text-no-clear", action="store_true")
    parser.add_argument("--text-centerline", action="store_true")
    parser.add_argument("--text-centerline-eps", type=float, default=0.25)
    parser.add_argument("--text-every", type=int, default=1)
    parser.add_argument("--text-stats", action="store_true")
    parser.add_argument("--policy", default="constant", choices=["constant", "yield", "lane-keep"])
    parser.add_argument("--yield-time", type=float, default=None)
    parser.add_argument("--yield-distance", type=float, default=None)
    parser.add_argument(
        "--scenario", default="random", choices=["random", "merge", "four_way", "ring", "outbound"]
    )
    parser.add_argument("--map-info", action="store_true")
    parser.add_argument("--target-speed", type=float, default=8.0)
    parser.add_argument(
        "--reward-mode",
        default="baseline",
        choices=["baseline", "sackmann_single", "sackmann_multi"],
    )
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--interactive", action="store_true")

    defaults = {action.dest: action.default for action in parser._actions}
    args = parser.parse_args()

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

    road_map = build_map(args.map, config)
    if args.map_info:
        _print_map_info(road_map)
        return

    yield_time = config.reward.time_gap_min if args.yield_time is None else float(args.yield_time)
    yield_distance = (
        config.reward.distance_min if args.yield_distance is None else float(args.yield_distance)
    )

    def policy_factory(name: str):
        if name == "yield":
            return RoundaboutYieldPolicy(
                road_map,
                target_speed=args.target_speed,
                yield_time=yield_time,
                yield_distance=yield_distance,
            )
        if name == "lane-keep":
            return LaneKeepPolicy(road_map, target_speed=args.target_speed)
        if name == "constant":
            return ConstantSpeedPolicy(road_map, target_speed=args.target_speed)
        raise ValueError(f"Unknown policy: {name}")

    policy = policy_factory(args.policy)
    reward_fn = RewardFunction(config.reward, road_map, config.geometry)

    sim = Simulator(config, road_map, policy, reward_fn)

    def scenario_factory(name: str) -> VehicleState:
        if name == "random":
            return sim.reset()
        if name not in {"merge", "four_way", "ring", "outbound"}:
            raise ValueError(f"Unknown scenario: {name}")
        return _scenario_state(
            config,
            road_map,
            name,
            sim.device,
            sim._generator,
            args.batch,
            args.vehicles,
        )

    state = scenario_factory(args.scenario)

    renderer = None
    if args.render:
        if args.render_obs and args.obs_actor is None:
            raise ValueError("--render-obs requires --obs-actor to select a single actor.")
        if args.render_obs and args.obs_type != "ray":
            raise ValueError("--render-obs is only supported with --obs-type ray.")
        renderer = PygameRenderer(
            road_map,
            fps=args.fps,
            show_observation=args.render_obs,
            obs_actor=args.obs_actor,
            ray_config=config.ray_observation if args.obs_type == "ray" else None,
        )

    text_renderer = None
    if args.text_render:
        text_renderer = TextRenderer(
            road_map,
            width=args.text_width,
            height=args.text_height,
            show_centerline=args.text_centerline,
            centerline_eps=args.text_centerline_eps,
        )

    if args.interactive:
        interactive_loop(
            sim, state, renderer, args.debug, text_renderer, args, policy_factory, scenario_factory
        )
        if renderer is not None:
            renderer.close()
        return

    _, ok = run_steps(sim, state, args.steps, renderer, args.debug, text_renderer, args)
    if renderer is not None:
        renderer.close()
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
