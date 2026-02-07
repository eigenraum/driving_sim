# Observations & Deviations

This file records mismatches versus the PPO chapter (Sackmann, Chapter 5) and design weaknesses observed during implementation.

## Current Deviations
- **Maps**: Only straight and circle maps exist. The oval single-agent track (Fig. 5.4) and the roundabout map with entry/exit segments are not implemented.
- **Observation semantics**: The full Table 3.1 observation vector exists, but conflicting/non-priority relations are currently placeholders. This is insufficient for right-of-way logic in multi-agent RL.
- **Reward function**: The current reward function is a generic progress/lane-keep/speed term, not the Chapter 5 reward (Eq. 5.41) or cooperative reward (Eq. 5.45).
- **Collision handling**: No culpability logic or speed-dependent collision penalty is implemented yet; collisions are treated uniformly.
- **Policy distribution**: PPO currently uses a plain Gaussian (not squashed) with shared trunk; Chapter 5 uses squashed Gaussian with independent log-std and separate policy/value networks.
- **Hyperparameters**: PPO settings do not yet match Appendix C.3/C.4 defaults (epochs, minibatch size, iterations, σ_min, etc.).
- **Initialization**: Random initialization currently differs from the single-agent (oval) and multi-agent (roundabout) initialization procedures described in Section 5.3.2 / 5.4.1.
- **Right-of-way penalties**: No implementation of time-gap/distance thresholds or closest-conflicting-vehicle logic.

## Planned Corrections
- Implement oval track map and roundabout map with lane segments, merge zones, and right-of-way rules.
- Implement Chapter 5 rewards and collision culpability.
- Replace policy distribution with squashed Gaussian and clamp σ_min.
- Align PPO hyperparameters and training settings with Tables C.3 and C.4.
- Add tests for reward and collision logic, and geometry of oval/roundabout maps.

## Known External Gaps
- The dissertation references real-world maps and dataset-derived statistics not available in this repo. Where values are unspecified, defaults will be chosen and documented.
