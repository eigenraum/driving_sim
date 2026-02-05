from __future__ import annotations

import argparse

from ppo_driving.core.config import SimulationConfig
from ppo_driving.core.env import MultiAgentEnv
from ppo_driving.core.maps import BaseMap, CircleMap, StraightMap
from ppo_driving.rl.ppo import ActorCritic, PPOConfig
from ppo_driving.rl.trainer import PPOTrainer


def build_map(name: str) -> BaseMap:
    if name == "straight":
        return StraightMap(length=200.0, lane_width=7.0)
    if name == "circle":
        return CircleMap(radius=25.0, lane_width=7.0, clockwise=False)
    raise ValueError(f"Unknown map: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="PPO Trainer (multi-agent shared policy)")
    parser.add_argument("--map", default="straight", choices=["straight", "circle"])
    parser.add_argument("--obs-type", default="feature", choices=["feature", "ray"])
    parser.add_argument("--num-rays", type=int, default=9)
    parser.add_argument("--ray-fov", type=float, default=3.14159)
    parser.add_argument("--ray-range", type=float, default=50.0)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--vehicles", type=int, default=12)
    parser.add_argument("--dt", type=float, default=0.2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=None)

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

    args = parser.parse_args()

    sim_cfg = SimulationConfig(
        dt=args.dt,
        batch_size=args.batch,
        num_vehicles=args.vehicles,
        device=args.device,
        seed=args.seed,
    )
    sim_cfg.observation_type = args.obs_type
    sim_cfg.ray_observation.num_rays = args.num_rays
    sim_cfg.ray_observation.fov = args.ray_fov
    sim_cfg.ray_observation.max_range = args.ray_range

    road_map = build_map(args.map)
    env = MultiAgentEnv(sim_cfg, road_map)

    state, obs = env.reset()
    obs_dim = obs.shape[-1]
    action_dim = 2

    policy = ActorCritic(obs_dim, action_dim).to(args.device)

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
        device=args.device,
    )

    trainer = PPOTrainer(env, policy, ppo_cfg)

    for update in range(1, args.updates + 1):
        state = trainer.collect_rollouts(state)
        metrics = trainer.update()
        print(
            f"update={update} policy_loss={metrics.policy_loss:.4f} "
            f"value_loss={metrics.value_loss:.4f} entropy={metrics.entropy:.4f} "
            f"total_loss={metrics.total_loss:.4f}"
        )


if __name__ == "__main__":
    main()
