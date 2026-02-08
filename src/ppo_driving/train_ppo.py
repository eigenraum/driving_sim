from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

from ppo_driving.core.config import SimulationConfig
from ppo_driving.core.config_loader import apply_config, load_yaml_config
from ppo_driving.core.env import MultiAgentEnv
from ppo_driving.core.maps import BaseMap, CircleMap, OvalMap, RoundaboutMap, StraightMap
from ppo_driving.rl.ppo import ActorCritic, PPOConfig
from ppo_driving.rl.tracking import ExperimentLogger, config_to_dict
from ppo_driving.rl.trainer import PPOTrainer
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


def _atomic_torch_save(payload: dict, path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def _live_render_loop(
    stop_event: mp.Event,
    checkpoint_dir: str,
    map_override: str | None,
    steps: int,
    device: str,
    poll_interval: float,
    batch_size: int,
    num_vehicles: int,
    render_obs: bool,
    obs_actor: int | None,
    fps: int,
    show_axes: bool,
    show_ids: bool,
    render_text: bool,
    text_width: int,
    text_height: int,
    text_no_clear: bool,
    text_every: int,
    text_follow_actor: int | None,
    text_follow_margin: float,
) -> None:
    checkpoint_path = Path(checkpoint_dir) / "checkpoint_last.pt"
    last_mtime: float | None = None

    while not stop_event.is_set():
        if not checkpoint_path.exists():
            time.sleep(poll_interval)
            continue

        try:
            mtime = checkpoint_path.stat().st_mtime
        except OSError:
            time.sleep(poll_interval)
            continue

        if last_mtime is not None and mtime == last_mtime:
            time.sleep(poll_interval)
            continue
        last_mtime = mtime

        try:
            payload = torch.load(checkpoint_path, map_location=device)
        except Exception:
            time.sleep(poll_interval)
            continue

        obs_dim = int(payload["obs_dim"])
        action_dim = int(payload["action_dim"])

        sim_cfg = SimulationConfig()
        if isinstance(payload.get("sim"), dict):
            apply_config(sim_cfg, payload["sim"])
        if sim_cfg.preferences.enabled:
            sim_cfg.observation.include_preferences = sim_cfg.preferences.include_in_obs

        sim_cfg.batch_size = batch_size
        sim_cfg.num_vehicles = num_vehicles
        sim_cfg.device = device

        map_name = map_override or payload.get("map", "straight")
        try:
            road_map = build_map(map_name, sim_cfg)
        except ValueError as exc:
            print(f"[live-render] {exc}", file=sys.stderr)
            time.sleep(poll_interval)
            continue

        env = MultiAgentEnv(sim_cfg, road_map)
        state, _ = env.reset()
        obs_sample = env.observe(state)
        if obs_sample.shape[-1] != obs_dim:
            print(
                f"[live-render] obs_dim mismatch: env={obs_sample.shape[-1]} checkpoint={obs_dim}",
                file=sys.stderr,
            )
            time.sleep(poll_interval)
            continue

        sigma_min = 1e-2
        if isinstance(payload.get("ppo"), dict):
            sigma_min = float(payload["ppo"].get("sigma_min", sigma_min))
        policy = ActorCritic(obs_dim, action_dim, sigma_min=sigma_min).to(device)
        policy.load_state_dict(payload["policy_state"])
        policy.eval()

        if render_obs and sim_cfg.observation_type != "ray":
            render_obs = False
        if render_obs and obs_actor is None:
            obs_actor = 0

        renderer = None
        text_renderer = None
        if render_text:
            text_renderer = TextRenderer(
                road_map,
                width=text_width,
                height=text_height,
                follow_actor=text_follow_actor,
                follow_margin=text_follow_margin,
            )
        else:
            renderer = PygameRenderer(
                road_map,
                fps=fps,
                show_observation=render_obs,
                obs_actor=obs_actor,
                ray_config=sim_cfg.ray_observation if sim_cfg.observation_type == "ray" else None,
                show_axes=show_axes,
                show_ids=show_ids,
            )

        limits = sim_cfg.limits
        accel_scale = 0.5 * (limits.max_accel - limits.min_accel)
        accel_bias = 0.5 * (limits.max_accel + limits.min_accel)
        steer_scale = limits.max_steer

        for step_idx in range(steps):
            if stop_event.is_set():
                break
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
            if renderer is not None and not renderer.render(
                state,
                obs=obs,
                collision_mask=step.info["collision"],
                offroad_mask=step.info["offroad"],
            ):
                renderer.close()
                return
            if text_renderer is not None and (text_every <= 1 or step_idx % text_every == 0):
                offroad = float(step.info["offroad"].float().mean().item())
                collision = float(step.info["collision"].float().mean().item())
                header = (
                    f"step={step_idx} mean_reward={step.reward.mean().item():.3f} "
                    f"offroad={offroad:.2f} collision={collision:.2f}"
                )
                text = text_renderer.render(
                    state,
                    actor=obs_actor,
                    clear=not text_no_clear,
                    header=header,
                    collision_mask=step.info["collision"],
                    offroad_mask=step.info["offroad"],
                )
                print(text, flush=True)

        if renderer is not None:
            renderer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="PPO Trainer (multi-agent shared policy)")
    parser.add_argument(
        "--map", default="straight", choices=["straight", "circle", "oval", "roundabout"]
    )
    parser.add_argument("--obs-type", default="feature", choices=["feature", "ray"])
    parser.add_argument("--num-rays", type=int, default=9)
    parser.add_argument("--ray-fov", type=float, default=3.14159)
    parser.add_argument("--ray-range", type=float, default=50.0)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--vehicles", type=int, default=12)
    parser.add_argument("--dt", type=float, default=0.2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--reward-mode",
        default="sackmann_single",
        choices=["baseline", "sackmann_single", "sackmann_multi"],
    )

    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--sigma-min", type=float, default=1e-2)
    parser.add_argument("--logdir", default="runs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--no-tensorboard", action="store_true")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--live-render", action="store_true")
    parser.add_argument("--live-render-steps", type=int, default=300)
    parser.add_argument(
        "--live-render-map",
        default=None,
        choices=["straight", "circle", "oval", "roundabout"],
    )
    parser.add_argument("--live-render-batch", type=int, default=1)
    parser.add_argument("--live-render-vehicles", type=int, default=None)
    parser.add_argument("--live-render-poll", type=float, default=0.5)
    parser.add_argument("--live-render-obs", action="store_true")
    parser.add_argument("--live-render-obs-actor", type=int, default=None)
    parser.add_argument("--live-render-fps", type=int, default=30)
    parser.add_argument("--live-render-axes", action="store_true")
    parser.add_argument("--live-render-ids", action="store_true")
    parser.add_argument("--live-render-text", action="store_true")
    parser.add_argument("--live-render-text-width", type=int, default=80)
    parser.add_argument("--live-render-text-height", type=int, default=40)
    parser.add_argument("--live-render-text-no-clear", action="store_true")
    parser.add_argument("--live-render-text-every", type=int, default=1)
    parser.add_argument("--live-render-text-follow", action="store_true")
    parser.add_argument("--live-render-text-follow-actor", type=int, default=None)
    parser.add_argument("--live-render-text-follow-margin", type=float, default=20.0)

    defaults = {action.dest: action.default for action in parser._actions}
    args = parser.parse_args()

    if args.live_render and args.no_save:
        raise ValueError("--live-render requires checkpoint saving (remove --no-save).")

    if args.live_render_text_follow_actor is not None:
        args.live_render_text_follow = True
    live_follow_actor = None
    if args.live_render_text_follow:
        live_follow_actor = args.live_render_text_follow_actor
        if live_follow_actor is None:
            live_follow_actor = (
                args.live_render_obs_actor if args.live_render_obs_actor is not None else 0
            )

    sim_cfg = SimulationConfig()
    if args.config:
        apply_config(sim_cfg, load_yaml_config(args.config))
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
    if args.reward_mode != defaults["reward_mode"]:
        sim_cfg.reward.mode = args.reward_mode

    road_map = build_map(args.map, sim_cfg)
    env = MultiAgentEnv(sim_cfg, road_map)

    state, obs = env.reset()
    obs_dim = obs.shape[-1]
    action_dim = 2

    policy = ActorCritic(obs_dim, action_dim, sigma_min=args.sigma_min).to(args.device)

    ppo_cfg = PPOConfig(
        rollout_steps=args.rollout_steps,
        update_epochs=args.epochs,
        minibatch_size=args.minibatch,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps,
        lr=args.lr,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        sigma_min=args.sigma_min,
        device=args.device,
    )

    trainer = PPOTrainer(env, policy, ppo_cfg)

    run_name = args.run_name or (
        f"ppo_{args.map}_{args.obs_type}_b{args.batch}_n{args.vehicles}_"
        f"{datetime.now():%Y%m%d_%H%M%S}"
    )
    logger = ExperimentLogger(args.logdir, run_name, enable_tensorboard=not args.no_tensorboard)
    logger.log_config(
        {
            "sim": config_to_dict(sim_cfg),
            "ppo": config_to_dict(ppo_cfg),
            "map": args.map,
            "obs_type": args.obs_type,
        }
    )

    checkpoint_dir = Path(args.checkpoint_dir) / run_name
    if not args.no_save or args.save_every > 0:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if args.live_render and args.save_every == 0:
        args.save_every = 1
        print("live-render enabled: forcing --save-every=1")

    def save_checkpoint(update: int, name: str) -> None:
        if args.no_save:
            return
        payload = {
            "policy_state": policy.state_dict(),
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "update": update,
            "sim": config_to_dict(sim_cfg),
            "ppo": config_to_dict(ppo_cfg),
            "map": args.map,
            "obs_type": args.obs_type,
        }
        _atomic_torch_save(payload, checkpoint_dir / name)

    stop_event: mp.Event | None = None
    render_process: mp.Process | None = None
    if args.live_render:
        if mp.get_start_method(allow_none=True) is None:
            mp.set_start_method("spawn")
        stop_event = mp.Event()
        render_batch = args.live_render_batch
        render_vehicles = args.live_render_vehicles or min(8, sim_cfg.num_vehicles)
        save_checkpoint(0, "checkpoint_last.pt")
        render_process = mp.Process(
            target=_live_render_loop,
            args=(
                stop_event,
                str(checkpoint_dir),
                args.live_render_map,
                args.live_render_steps,
                args.device,
                args.live_render_poll,
                render_batch,
                render_vehicles,
                args.live_render_obs,
                args.live_render_obs_actor,
                args.live_render_fps,
                args.live_render_axes,
                args.live_render_ids,
                args.live_render_text,
                args.live_render_text_width,
                args.live_render_text_height,
                args.live_render_text_no_clear,
                args.live_render_text_every,
                live_follow_actor,
                args.live_render_text_follow_margin,
            ),
        )
        render_process.start()

    try:
        for update in range(1, args.updates + 1):
            state, rollout = trainer.collect_rollouts(state)
            metrics = trainer.update()
            logger.log_scalar("rollout/reward_mean", rollout.reward_mean, update)
            logger.log_scalar("rollout/reward_std", rollout.reward_std, update)
            logger.log_scalar("rollout/done_rate", rollout.done_rate, update)
            logger.log_scalar("loss/policy", metrics.policy_loss, update)
            logger.log_scalar("loss/value", metrics.value_loss, update)
            logger.log_scalar("loss/entropy", metrics.entropy, update)
            logger.log_scalar("loss/total", metrics.total_loss, update)
            if args.save_every > 0 and update % args.save_every == 0:
                save_checkpoint(update, f"checkpoint_{update:06d}.pt")
                save_checkpoint(update, "checkpoint_last.pt")
            print(
                f"update={update} policy_loss={metrics.policy_loss:.4f} "
                f"value_loss={metrics.value_loss:.4f} entropy={metrics.entropy:.4f} "
                f"total_loss={metrics.total_loss:.4f}"
            )
    finally:
        save_checkpoint(args.updates, "checkpoint_last.pt")
        logger.close()
        if stop_event is not None and render_process is not None:
            stop_event.set()
            render_process.join(timeout=5.0)


if __name__ == "__main__":
    main()
