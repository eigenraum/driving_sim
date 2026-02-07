from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ppo_driving.core.config import SimulationConfig
from ppo_driving.core.env import MultiAgentEnv
from ppo_driving.core.maps import BaseMap, CircleMap, StraightMap
from ppo_driving.rl.ppo import ActorCritic
from ppo_driving.viz.pygame_viz import PygameRenderer


def build_map(name: str) -> BaseMap:
    if name == "straight":
        return StraightMap(length=200.0, lane_width=7.0)
    if name == "circle":
        return CircleMap(radius=25.0, lane_width=7.0, clockwise=False)
    raise ValueError(f"Unknown map: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a PPO policy")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--map", default="straight", choices=["straight", "circle"])
    parser.add_argument("--obs-type", default="feature", choices=["feature", "ray"])
    parser.add_argument("--num-rays", type=int, default=9)
    parser.add_argument("--ray-fov", type=float, default=3.14159)
    parser.add_argument("--ray-range", type=float, default=50.0)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--vehicles", type=int, default=12)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--dt", type=float, default=0.2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--render-obs", action="store_true")
    parser.add_argument("--obs-actor", type=int, default=None)

    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    payload = torch.load(checkpoint_path, map_location=args.device)
    obs_dim = int(payload["obs_dim"])
    action_dim = int(payload["action_dim"])

    sim_cfg = SimulationConfig(
        dt=args.dt,
        batch_size=args.batch,
        num_vehicles=args.vehicles,
        device=args.device,
    )
    sim_cfg.observation_type = args.obs_type
    sim_cfg.ray_observation.num_rays = args.num_rays
    sim_cfg.ray_observation.fov = args.ray_fov
    sim_cfg.ray_observation.max_range = args.ray_range

    road_map = build_map(args.map)
    env = MultiAgentEnv(sim_cfg, road_map)
    state, _ = env.reset()

    policy = ActorCritic(obs_dim, action_dim).to(args.device)
    policy.load_state_dict(payload["policy_state"])
    policy.eval()

    limits = sim_cfg.limits
    accel_scale = 0.5 * (limits.max_accel - limits.min_accel)
    accel_bias = 0.5 * (limits.max_accel + limits.min_accel)
    steer_scale = limits.max_steer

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
        )

    for _ in range(args.steps):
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
        if step.done.any():
            state = env.reset_done(state, step.done)
        if renderer is not None and not renderer.render(state, obs=obs):
            break

    if renderer is not None:
        renderer.close()


if __name__ == "__main__":
    main()
