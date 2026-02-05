# PPO Driving Simulator (Chapter 3)

This project implements the Chapter 3 simulator from the Sackmann dissertation, with a kinematic bicycle model, batched vectorized simulation in PyTorch, modular policies and rewards, and an optional pygame visualizer.

## Features
- Kinematic bicycle model (steering + acceleration) with realistic limits
- Batched simulation across multiple traffic situations and vehicles
- Observation vector aligned with Table 3.1 (22 features, with defaults)
- Ray-based perception option (distances to vehicles + lane boundaries)
- Simple maps (straight road, circle track)
- Pluggable policy module (default: constant-speed lane following)
- Configurable reward function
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

## Notes
The simulator is written to be easy to extend. Replace:
- `ppo_driving.core.policy.ConstantSpeedPolicy` with another policy
- `ppo_driving.viz.pygame_viz.PygameRenderer` with another renderer
- `ppo_driving.core.rewards.RewardFunction` with another reward model
