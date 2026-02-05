# Plan

## Previous Tasks (Completed)
- Implemented Chapter 3 simulator core with kinematic bicycle model, vectorized batched simulation, and modular components.
- Added simple maps (straight and circle) and pygame visualization.
- Added configurable rewards and a simple constant-speed policy.
- Introduced professional project structure (`src/` layout, pyproject, pre-commit, Ruff).
- Implemented multi-agent RL environment wrapper.
- Added ray-based observation model and CLI support for observation selection.
- Added ray observation visualization for a single selected actor.
- Fixed ray overlay to stop at the nearest hit (vehicle or boundary).
- Added tests for ray distance computations (boundary + vehicle).

## Future Tasks (Planned)
- Investigate and fix any remaining ray distance computation issues identified by tests or visual inspection.
- Add more maps (e.g., roundabout) and richer observation types.
- Implement a trainable multi-agent policy (e.g., PPO) and training pipeline.
- Extend reward shaping and termination conditions for RL training.
- Add CI to run Ruff and pytest on each commit/PR.
