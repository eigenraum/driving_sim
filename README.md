# PPO Driving Simulator 

**Warning:** This codebase is entirely AI-generated. It has not been reviewed by a human engineer.

This project implements a microscopic driving simulator, with a kinematic bicycle model, batched vectorized simulation in PyTorch, modular policies and rewards, and an optional pygame visualizer.

## Features
- Kinematic bicycle model (steering + acceleration) with realistic limits
- Batched simulation across multiple traffic situations and vehicles
- Observation vector aligned with Table 3.1 (22 features, with defaults)
- Ray-based perception option (distances to vehicles + lane boundaries)
- Simple maps (straight, circle, oval, roundabout)
- Pluggable policy module (default: constant-speed lane following)
- Configurable reward function (baseline, Sackmann single-agent, cooperative multi-agent)
- Preference-conditioned observations and rewards (optional)
- Optional pygame visualization
- CLI with interactive mode for debugging
- Multi-agent RL environment wrapper (`MultiAgentEnv`)

## Requirements
- Python 3.10+

Install (recommended, editable with dev tools):

```bash
pip install -e ".[dev]"
pre-commit install
```

Or install runtime deps only:

```bash
pip install -e .
```

## CLI Usage
Run a simple simulation:

```bash
python -m ppo_driving.cli --map straight --steps 200 --vehicles 12 --render
```

Or use the script entrypoint:

```bash
ppo-driving --map straight --steps 200 --vehicles 12 --render
```

Use the central config file (defaults to `config.yaml` if present):

```bash
ppo-driving --config config.yaml --map oval --render
```

## PPO Training (Multi-Agent)
All agents share a single policy and their experiences are aggregated in a central buffer.

```bash
ppo-driving-train --map straight --batch 4 --vehicles 12 --updates 200
```

## Live Training Visualization
Render a single scene asynchronously while training runs in the background. The renderer reloads
the latest checkpoint and replays a short rollout.

```bash
ppo-driving-train --map straight --live-render --live-render-steps 300
```

Render on a different map than training:

```bash
ppo-driving-train --map straight --live-render --live-render-map circle
```

Train with the Sackmann multi-agent reward + preferences:

```bash
ppo-driving-train --map roundabout --reward-mode sackmann_multi --config config.yaml
```

Ray observations for training:

```bash
ppo-driving-train --obs-type ray --num-rays 11 --ray-fov 3.14159 --ray-range 60
```

## Experiment Tracking
Runs are logged under `runs/` with per-run folders. Metrics are written to `metrics.csv`
and, if TensorBoard is available, to TensorBoard event files.

To compare, zoom, and highlight runs:

```bash
tensorboard --logdir runs
```

## Visualize a Trained Policy
Training saves a checkpoint to `checkpoints/<run_name>/checkpoint_last.pt`. To render the
final policy:

```bash
ppo-driving-eval --checkpoint checkpoints/<run_name>/checkpoint_last.pt --render
```

Render ray observations for a single actor:

```bash
ppo-driving-eval --checkpoint checkpoints/<run_name>/checkpoint_last.pt --render --render-obs --obs-actor 0 --obs-type ray
```

Interactive CLI (step/run/reset):

```bash
python -m ppo_driving.cli --map circle --render --interactive
```

Helpful flags:
- `--debug` prints mean reward/speed per step
- `--batch` runs multiple situations in parallel (render shows the first one)
- `--target-speed` changes the constant-speed policy target
- `--obs-type ray` uses ray-based observations (see `--num-rays`, `--ray-fov`, `--ray-range`)
- `--render-obs --obs-actor 0` overlays ray observations for a single actor
- `--render-obs --obs-actor 0` overlays ray observations for a single selected vehicle (requires `--obs-type ray`)
- `--reward-mode sackmann_single|sackmann_multi` selects the Chapter 5 reward variants
- `--config` loads central settings (maps, preferences, reward defaults)
- `--live-render` starts an async visualization loop during training

## Notes
The simulator is written to be easy to extend. Replace:
- `ppo_driving.core.policy.ConstantSpeedPolicy` with another policy
- `ppo_driving.viz.pygame_viz.PygameRenderer` with another renderer
- `ppo_driving.core.rewards.RewardFunction` with another reward model
