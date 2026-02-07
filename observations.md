# Observations & Deviations

This file records mismatches versus the PPO chapter (Sackmann, Chapter 5) and design weaknesses observed during implementation.

## Current Deviations
- **Maps**: Only straight and circle maps exist. The oval single-agent track (Fig. 5.4) and the roundabout map with entry/exit segments are not implemented.
- **Observation semantics**: The full Table 3.1 observation vector exists, but conflicting/non-priority relations are currently placeholders. This is insufficient for right-of-way logic in multi-agent RL.
- **Reward function**: Single-agent reward now matches Eq. 5.41, but the cooperative multi-agent reward (Eq. 5.45) and its time-gap/distance/right-of-way penalties are not implemented.
- **Collision handling**: No culpability logic or speed-dependent collision penalty is implemented yet; collisions are treated uniformly.
- **Policy distribution**: PPO now uses a squashed Gaussian with separate policy/value networks, but preference inputs for heterogeneous driver traits are not implemented.
- **Hyperparameters**: PPO settings do not yet match Appendix C.3/C.4 defaults (epochs, minibatch size, iterations, σ_min, etc.).
- **Initialization**: Random initialization currently differs from the single-agent (oval) and multi-agent (roundabout) initialization procedures described in Section 5.3.2 / 5.4.1.
- **Right-of-way penalties**: No implementation of time-gap/distance thresholds or closest-conflicting-vehicle logic.

## Planned Corrections
- Implement oval track map and roundabout map with lane segments, merge zones, and right-of-way rules.
- Implement cooperative reward (Eq. 5.45) and collision culpability logic.
- Add preference-conditioned policy inputs for heterogeneous driver traits.
- Align PPO hyperparameters and training settings with Tables C.3 and C.4.
- Add tests for reward and collision logic, and geometry of oval/roundabout maps.

## Known External Gaps
- The dissertation references real-world maps and dataset-derived statistics not available in this repo. Where values are unspecified, defaults will be chosen and documented.
