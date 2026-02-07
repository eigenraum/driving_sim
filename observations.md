# Observations & Deviations

This file records mismatches versus the PPO chapter (Sackmann, Chapter 5) and design weaknesses observed during implementation.

## Current Deviations
- **Maps**: Oval and roundabout maps are now implemented, but the roundabout geometry is a simplified single-lane model (no explicit merge zones or multiple lane priorities).
- **Observation semantics**: The full Table 3.1 observation vector exists, but conflicting/non-priority relations are still placeholders. Right-of-way features for the roundabout remain approximate.
- **Reward function**: Cooperative reward terms (Eq. 5.45–5.48) are implemented, but right-of-way penalties use a simplified closest-conflicting-vehicle heuristic.
- **Collision handling**: Culpability logic is implemented with simplified rules (rear-end and merge-buffer handling), not a full traffic rule system.
- **Policy distribution**: PPO uses a squashed Gaussian with separate policy/value networks and preference inputs; heterogeneous driver traits are supported but not yet validated against the thesis results.
- **Hyperparameters**: PPO settings do not yet match Appendix C.3/C.4 defaults (epochs, minibatch size, iterations, σ_min, etc.).
- **Initialization**: Random initialization currently differs from the single-agent (oval) and multi-agent (roundabout) initialization procedures described in Section 5.3.2 / 5.4.1.
- **Right-of-way penalties**: No implementation of time-gap/distance thresholds or closest-conflicting-vehicle logic.

## Planned Corrections
- Refine roundabout geometry and explicit merge-zone modeling for right-of-way rules.
- Validate cooperative reward and culpability logic against the thesis figures.
- Evaluate preference-conditioned policies for aggressive/careful settings.
- Align PPO hyperparameters and training settings with Tables C.3 and C.4.
- Add tests for reward and collision logic, and geometry of oval/roundabout maps.

## Known External Gaps
- The dissertation references real-world maps and dataset-derived statistics not available in this repo. Where values are unspecified, defaults will be chosen and documented.
