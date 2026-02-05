# Agent Style Guide

This project favors clarity, modularity, and vectorized PyTorch implementations.

## Coding Style
- Use type hints and dataclasses for configuration and state.
- Keep modules small and focused (core sim, observations, policies, rewards, viz, env).
- Prefer vectorized operations over Python loops for simulation logic.
- Avoid NumPy unless absolutely necessary.

## Architecture Expectations
- Keep simulation core independent of visualization.
- Observation models must be pluggable and isolated from policy logic.
- Policies should only depend on observations and state (no rendering or I/O).
- Environment wrappers should be thin and composable.

## Testing
- Add targeted unit tests for geometry/physics and observation math.
- Prefer simple, deterministic test fixtures with small tensors.

## Tooling
- Format with Ruff (`ruff format`).
- Lint with Ruff (`ruff check`).
- Use pre-commit hooks before commits.

## Documentation
- Update README when adding user-facing flags or behaviors.
- Keep `plan.md` current with completed and next tasks.
