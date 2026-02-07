from __future__ import annotations

import sys
from pathlib import Path

import torch
from ppo_driving import cli, eval_ppo, train_ppo
from ppo_driving.core.config import SimulationConfig
from ppo_driving.core.env import MultiAgentEnv
from ppo_driving.core.maps import StraightMap
from ppo_driving.rl.ppo import ActorCritic
from ppo_driving.rl.tracking import config_to_dict


def _run_main(monkeypatch, argv: list[str], main_fn) -> None:
    monkeypatch.setattr(sys, "argv", argv)
    main_fn()


def _make_checkpoint(tmp_path: Path) -> Path:
    sim_cfg = SimulationConfig()
    sim_cfg.batch_size = 1
    sim_cfg.num_vehicles = 1

    road_map = StraightMap(
        length=sim_cfg.maps.straight.length,
        lane_width=sim_cfg.maps.straight.lane_width,
    )
    env = MultiAgentEnv(sim_cfg, road_map)
    state, _ = env.reset()
    obs = env.observe(state)
    obs_dim = obs.shape[-1]
    action_dim = 2

    policy = ActorCritic(obs_dim, action_dim)
    payload = {
        "policy_state": policy.state_dict(),
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "sim": config_to_dict(sim_cfg),
        "map": "straight",
        "obs_type": sim_cfg.observation_type,
    }
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(payload, checkpoint_path)
    return checkpoint_path


def test_cli_sim_smoke(monkeypatch) -> None:
    root = Path(__file__).resolve().parents[1]
    config_path = root / "config.yaml"
    _run_main(
        monkeypatch,
        [
            "ppo-driving",
            "--map",
            "roundabout",
            "--steps",
            "2",
            "--batch",
            "1",
            "--vehicles",
            "2",
            "--config",
            str(config_path),
        ],
        cli.main,
    )


def test_cli_train_smoke(monkeypatch, tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    config_path = root / "config.yaml"
    _run_main(
        monkeypatch,
        [
            "ppo-driving-train",
            "--map",
            "roundabout",
            "--batch",
            "1",
            "--vehicles",
            "1",
            "--rollout-steps",
            "2",
            "--updates",
            "1",
            "--epochs",
            "1",
            "--minibatch",
            "2",
            "--no-tensorboard",
            "--no-save",
            "--logdir",
            str(tmp_path),
            "--checkpoint-dir",
            str(tmp_path),
            "--run-name",
            "smoke",
            "--config",
            str(config_path),
        ],
        train_ppo.main,
    )


def test_cli_eval_smoke(monkeypatch, tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    config_path = root / "config.yaml"
    checkpoint = _make_checkpoint(tmp_path)
    _run_main(
        monkeypatch,
        [
            "ppo-driving-eval",
            "--checkpoint",
            str(checkpoint),
            "--steps",
            "2",
            "--batch",
            "1",
            "--vehicles",
            "1",
            "--config",
            str(config_path),
        ],
        eval_ppo.main,
    )
