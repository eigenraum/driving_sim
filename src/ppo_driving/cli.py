from __future__ import annotations

import argparse
import sys

import torch

from ppo_driving.core.config import SimulationConfig
from ppo_driving.core.config_loader import apply_config, load_yaml_config
from ppo_driving.core.maps import BaseMap, CircleMap, OvalMap, RoundaboutMap, StraightMap
from ppo_driving.core.policy import ConstantSpeedPolicy, RoundaboutYieldPolicy
from ppo_driving.core.rewards import RewardFunction
from ppo_driving.core.simulator import Simulator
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
        if text_renderer is not None:
            header = None
            if args.text_stats:
                offroad = float(result.info["offroad"].float().mean().item())
                collision = float(result.info["collision"].float().mean().item())
                header = (
                    f"step={k} mean_reward={result.reward.mean().item():.3f} "
                    f"offroad={offroad:.2f} collision={collision:.2f}"
                )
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
) -> None:
    print("Interactive CLI. Commands: step [n], run [n], reset, stats, quit")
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
    parser.add_argument("--text-stats", action="store_true")
    parser.add_argument("--policy", default="constant", choices=["constant", "yield"])
    parser.add_argument("--yield-time", type=float, default=None)
    parser.add_argument("--yield-distance", type=float, default=None)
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
    yield_time = config.reward.time_gap_min if args.yield_time is None else float(args.yield_time)
    yield_distance = (
        config.reward.distance_min if args.yield_distance is None else float(args.yield_distance)
    )
    if args.policy == "yield":
        policy = RoundaboutYieldPolicy(
            road_map,
            target_speed=args.target_speed,
            yield_time=yield_time,
            yield_distance=yield_distance,
        )
    else:
        policy = ConstantSpeedPolicy(road_map, target_speed=args.target_speed)
    reward_fn = RewardFunction(config.reward, road_map, config.geometry)

    sim = Simulator(config, road_map, policy, reward_fn)
    state = sim.reset()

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
        )

    if args.interactive:
        interactive_loop(sim, state, renderer, args.debug, text_renderer, args)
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
