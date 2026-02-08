# Plan

## Recently Implemented Ideas
- Added map info JSON export for structured geometry metadata.
- Added map bounds JSON export for tooling-friendly viewport data.
- Added map centerline JSON export with configurable sampling.
- Added map centerline sampling control for CSV/JSON exports.
- Added reward CSV actor selection to mirror other exports.
- Added reward CSV filtering to include only active vehicles.
- Added action CSV filtering to include only active vehicles.
- Added state CSV filtering to include only active vehicles.
- Added observation CSV export with optional flat columns.
- Added a coast policy baseline (zero accel/steer).
- Added tests for centerline path generation across maps.
- Added CLI smoke test coverage for map export outputs.
- Fixed StraightMap centerline generation to avoid roundabout geometry leakage.
- Added roundabout centerline paths for visualization and export.
- Added map centerline CSV export for quick geometry inspection.
- Added pygame centerline overlay rendering.
- Added per-step action CSV export with actor selection.
- Added per-step state CSV export with actor selection.
- Added per-step reward CSV export with auto header and info columns.
- Added stop-on-offroad/collision/nan flags for CLI runs.
- Added max-runtime guard to abort long-running CLI sessions.
- Added brake policy baseline with configurable deceleration.
- Added epsilon-random policy wrapper with optional seeding.
- Added tests for brake and epsilon policy wrappers.
- Added a random policy baseline and noise wrapper for policies.
- Added policy noise seeding for reproducible stochastic actions.
- Added CLI overrides for accel/steer/speed limits.
- Added active-vehicle count control on reset and load.
- Added action statistics logging with configurable frequency.
- Added per-step metrics CSV export.
- Added reset statistics reporting with JSON output.
- Added NaN/Inf checks for state/action tensors.
- Added selective reset toggles for offroad vs. collision events.
- Added render toggles for collision/offroad highlights.
- Added inactive-vehicle rendering in pygame.
- Added text highlight toggles for collision/offroad glyphs.
- Added pygame follow-camera support for an actor.
- Added pygame zoom control and velocity vector overlays.
- Added pygame render throttling via `--render-every`.
- Added render snapshot sequences with step-based filenames.
- Added text snapshot sequences with step-based filenames.
- Added CLI reward breakdown summaries and JSON output.
- Added CLI observation summary JSON with mean/std.
- Added CLI trajectory CSV export with actor selection.
- Added CLI text grid character customization.
- Added CLI map bounds output for quick inspection.
- Added CLI step sleep to slow down simulation loops.
- Added text renderer legend/bounds integration for better debugging.
- Added CLI summaries with optional JSON export.
- Added CLI state load/save for reproducible sim starts.
- Added text legend output for glyph decoding.
- Added text grid overlay for spatial debugging.
- Added text bounds header to inspect camera framing.
- Added text snapshot export for offline inspection.
- Added pygame trail rendering for motion debugging.
- Added pygame trail actor selection and length control.
- Added pygame HUD overlay for quick stats.
- Added configurable render window size in the CLI.
- Added render trail-all toggle for multi-vehicle visualization.
- Added text renderer tests for grid and legend.
- Added CLI observation statistics output with configurable frequency.
- Added JSONL observation dumps for offline debugging.
- Added per-actor selection for observation dumps.
- Added axis overlays in the ASCII renderer.
- Added actor ID glyphs in the ASCII renderer.
- Added axis overlays in the pygame renderer.
- Added actor ID labels in the pygame renderer.
- Added renderer snapshot export to PNG files.
- Added evaluation seeding for deterministic runs.
- Added evaluation auto-reset and max-episode step controls.
- Added live-render axes/ID toggles for PPO training visuals.
- Added CLI config printout for quick inspection.
- Added text follow mode to center ASCII view around a selected actor.
- Added collision/offroad glyphs in the text renderer.
- Added collision/offroad color highlights in pygame rendering.
- Added CLI JSONL state dumps with step throttling.
- Added CLI auto-reset on done and max-episode step resets.
- Added interactive CLI commands for seed and map switching.
- Added eval summary JSON output for quick comparisons.
- Added live-render text follow options during PPO training.
- Passed collision/offroad masks through all renderers for richer debugging.
- Added text renderer tests for follow + mask glyphs.
- Implemented bidirectional entry/exit lanes on roundabout arms (per-lane headings + s-coordinates + entry detection).
- Added a text-mode live renderer for training runs to debug headless/terminal sessions.
- Added roundabout boundary ray intersections so observations stop at arms and ring.
- Added a roundabout yield policy (baseline heuristic for merging priority).
- Added text renderer headers for live telemetry during CLI runs.
- Added lane-keep policy with lateral centering and speed moderation.
- Added yield mask detection for roundabout policy with per-step yield counts.
- Added interactive policy switching in the CLI.
- Added scenario presets for deterministic roundabout merges and ring traffic.
- Added interactive probe command to inspect lane geometry at coordinates or actors.
- Added text centerline overlay for map debugging.
- Added text render throttling to reduce terminal spam.
- Added evaluation summaries (reward/offroad/collision rates) to `ppo-driving-eval`.
- Added map info printing for quick geometry inspection.
- Added richer text telemetry (mean speed and active counts).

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
- Implemented a shared-policy PPO scaffold, training entrypoint, and basic evaluation.
- Added experiment tracking (CSV + optional TensorBoard) and checkpoints.
- Aligned PPO policy with squashed Gaussian actions and action scaling.
- Implemented Sackmann single-agent reward mode and tests.
- Added preference-conditioned observations and cooperative reward terms.
- Implemented oval and roundabout maps.

## PPO Reproduction Plan (Chapter 5)
1. **Document PPO chapter requirements**
   - Extract PPO/GAE formulas, policy/value architecture, squashed Gaussian action distribution, and hyperparameters from Chapter 5 + Appendix C.3/C.4.
   - Capture single-agent setup (oval track, 11-dim observation, reward 5.41) and multi-agent setup (roundabout, 22-dim observation, collision handling, reward 5.45).
2. **Align policy + value networks**
   - Separate policy and value networks with shapes `(obs, 50, 50, outputs)` using tanh.
   - Implement squashed Gaussian policy with independent log-std (clamped to σ_min=1e-2).
   - Scale outputs to physical ranges (accel in [-7, 3], steer in [-π/7, π/7]).
3. **Implement RL reward functions**
   - Single-agent reward (Eq. 5.41): log-velocity reward, quadratic accel penalties, off-track penalty.
   - Multi-agent extensions: collision penalty with culpability (Eq. 5.44) + time-gap, distance, right-of-way penalties (Eq. 5.45–5.48).
4. **Implement training environments**
   - Oval track map (Figure 5.4) with Frenet coordinates for single-agent training.
   - Roundabout map + route intentions + conflict detection for multi-agent training.
5. **Match training hyperparameters**
   - PPO iterations, clip, minibatch, epochs, rollout length, dt, batch sizes (Tables C.3/C.4).
6. **Evaluation + visualization**
   - Render learned policy on the oval and roundabout maps, including demonstration scenarios.
   - Add metrics for collisions, off-track rates, and returns.
7. **Testing + documentation**
   - Add unit tests for squashed Gaussian, reward computations, culpability rules, and map geometry.
   - Write `observations.md` documenting deviations/limitations and missing dataset/map details.

## Execution Status
- Step 1: **Complete** (PPO chapter extracted; plan + deviations documented).
- Step 2: **Complete** (policy/value nets + squashed Gaussian + scaling).
- Step 3: **In progress** (cooperative reward + culpability implemented; validate vs. thesis).
- Step 4: **Complete** (oval + roundabout maps added).
- Step 5–7: **Pending** (will execute sequentially with commits + tests per step).
