from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ppo_driving.core.config import SimulationConfig
from ppo_driving.core.config_loader import apply_config, load_yaml_config
from ppo_driving.core.env import MultiAgentEnv
from ppo_driving.core.maps import BaseMap, CircleMap, OvalMap, RoundaboutMap, StraightMap
from ppo_driving.rl.ppo import ActorCritic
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a PPO policy")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--map", default="straight", choices=["straight", "circle", "oval", "roundabout"]
    )
    parser.add_argument("--obs-type", default="feature", choices=["feature", "ray"])
    parser.add_argument("--num-rays", type=int, default=9)
    parser.add_argument("--ray-fov", type=float, default=3.14159)
    parser.add_argument("--ray-range", type=float, default=50.0)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--vehicles", type=int, default=12)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--dt", type=float, default=0.2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--render-obs", action="store_true")
    parser.add_argument("--obs-actor", type=int, default=None)
    parser.add_argument("--render-axes", action="store_true")
    parser.add_argument("--render-ids", action="store_true")
    parser.add_argument("--text-render", action="store_true")
    parser.add_argument("--text-width", type=int, default=80)
    parser.add_argument("--text-height", type=int, default=40)
    parser.add_argument("--text-no-clear", action="store_true")
    parser.add_argument("--text-centerline", action="store_true")
    parser.add_argument("--text-centerline-eps", type=float, default=0.25)
    parser.add_argument("--text-every", type=int, default=1)
    parser.add_argument("--text-follow", action="store_true")
    parser.add_argument("--text-follow-actor", type=int, default=None)
    parser.add_argument("--text-follow-margin", type=float, default=20.0)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--no-summary", dest="summary", action="store_false")
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--auto-reset", action="store_true")
    parser.add_argument("--no-auto-reset", dest="auto_reset", action="store_false")
    parser.add_argument("--max-episode-steps", type=int, default=0)
    parser.set_defaults(summary=True)
    parser.set_defaults(auto_reset=True)

    defaults = {action.dest: action.default for action in parser._actions}
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    payload = torch.load(checkpoint_path, map_location=args.device)
    obs_dim = int(payload["obs_dim"])
    action_dim = int(payload["action_dim"])

    sim_cfg = SimulationConfig()
    if args.config:
        apply_config(sim_cfg, load_yaml_config(args.config))
    if isinstance(payload.get("sim"), dict):
        apply_config(sim_cfg, payload["sim"])
    if sim_cfg.preferences.enabled:
        sim_cfg.observation.include_preferences = sim_cfg.preferences.include_in_obs

    if args.dt != defaults["dt"]:
        sim_cfg.dt = args.dt
    if args.batch != defaults["batch"]:
        sim_cfg.batch_size = args.batch
    if args.vehicles != defaults["vehicles"]:
        sim_cfg.num_vehicles = args.vehicles
    if args.device != defaults["device"]:
        sim_cfg.device = args.device
    if args.seed != defaults["seed"]:
        sim_cfg.seed = args.seed
    if args.obs_type != defaults["obs_type"]:
        sim_cfg.observation_type = args.obs_type
    if args.num_rays != defaults["num_rays"]:
        sim_cfg.ray_observation.num_rays = args.num_rays
    if args.ray_fov != defaults["ray_fov"]:
        sim_cfg.ray_observation.fov = args.ray_fov
    if args.ray_range != defaults["ray_range"]:
        sim_cfg.ray_observation.max_range = args.ray_range

    road_map = build_map(args.map, sim_cfg)
    env = MultiAgentEnv(sim_cfg, road_map)
    state, _ = env.reset()

    obs_sample = env.observe(state)
    if obs_sample.shape[-1] != obs_dim:
        raise ValueError(
            f"Observation dim mismatch: env has {obs_sample.shape[-1]} features but checkpoint "
            f"expects {obs_dim}. Check --config/--obs-type or preference settings."
        )

    policy = ActorCritic(obs_dim, action_dim).to(args.device)
    policy.load_state_dict(payload["policy_state"])
    policy.eval()

    limits = sim_cfg.limits
    accel_scale = 0.5 * (limits.max_accel - limits.min_accel)
    accel_bias = 0.5 * (limits.max_accel + limits.min_accel)
    steer_scale = limits.max_steer

    if args.text_follow_actor is not None:
        args.text_follow = True
    follow_actor = None
    if args.text_follow:
        follow_actor = args.text_follow_actor
        if follow_actor is None:
            follow_actor = args.obs_actor if args.obs_actor is not None else 0

    renderer = None
    if args.render:
        if args.render_obs and args.obs_actor is None:
            raise ValueError("--render-obs requires --obs-actor to select a single actor.")
        if args.render_obs and args.obs_type != "ray":
            raise ValueError("--render-obs is only supported with --obs-type ray.")
        renderer = PygameRenderer(
            road_map,
            show_observation=args.render_obs,
            obs_actor=args.obs_actor,
            ray_config=sim_cfg.ray_observation if args.obs_type == "ray" else None,
            show_axes=args.render_axes,
            show_ids=args.render_ids,
        )
    text_renderer = None
    if args.text_render:
        text_renderer = TextRenderer(
            road_map,
            width=args.text_width,
            height=args.text_height,
            show_centerline=args.text_centerline,
            centerline_eps=args.text_centerline_eps,
            follow_actor=follow_actor,
            follow_margin=args.text_follow_margin,
        )

    total_reward = 0.0
    total_offroad = 0.0
    total_collision = 0.0
    total_done = 0.0
    total_steps = 0
    episode_steps = 0

    for step_idx in range(args.steps):
        obs = env.observe(state)
        batch_size, num_vehicles, _ = obs.shape
        obs_flat = obs.view(batch_size * num_vehicles, obs_dim)
        with torch.no_grad():
            dist, _ = policy(obs_flat)
            action_raw = dist.mean
        accel = action_raw[..., 0] * accel_scale + accel_bias
        steer = action_raw[..., 1] * steer_scale
        action_flat = torch.stack([accel, steer], dim=-1)
        action = action_flat.view(batch_size, num_vehicles, action_dim)
        step = env.step(state, action)
        state = step.state
        total_reward += float(step.reward.mean().item())
        total_offroad += float(step.info["offroad"].float().mean().item())
        total_collision += float(step.info["collision"].float().mean().item())
        total_done += float(step.done.float().mean().item())
        total_steps += 1
        episode_steps += 1
        if args.auto_reset and step.done.any():
            state = env.reset_done(state, step.done)
            if bool(step.done.all().item()):
                episode_steps = 0
        if args.max_episode_steps and episode_steps >= args.max_episode_steps:
            state, _ = env.reset()
            episode_steps = 0
        if renderer is not None and not renderer.render(
            state,
            obs=obs,
            collision_mask=step.info["collision"],
            offroad_mask=step.info["offroad"],
        ):
            break
        if text_renderer is not None and (args.text_every <= 1 or step_idx % args.text_every == 0):
            text = text_renderer.render(
                state,
                actor=args.obs_actor,
                clear=not args.text_no_clear,
                collision_mask=step.info["collision"],
                offroad_mask=step.info["offroad"],
            )
            print(text, flush=True)

    if renderer is not None:
        renderer.close()

    if total_steps > 0:
        summary = {
            "mean_reward": total_reward / total_steps,
            "offroad_rate": total_offroad / total_steps,
            "collision_rate": total_collision / total_steps,
            "done_rate": total_done / total_steps,
            "steps": total_steps,
        }
        if args.summary:
            print(
                "summary",
                f"mean_reward={summary['mean_reward']:.3f}",
                f"offroad_rate={summary['offroad_rate']:.3f}",
                f"collision_rate={summary['collision_rate']:.3f}",
                f"done_rate={summary['done_rate']:.3f}",
            )
        if args.summary_json:
            with open(args.summary_json, "w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()
