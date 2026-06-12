# Notes

## PPO Components

The implementation includes the core components expected from PPO:

- stochastic Gaussian policy for continuous actions
- value function baseline
- rollout collection
- Generalized Advantage Estimation
- clipped policy loss
- value loss
- entropy bonus
- gradient clipping
- learning-rate annealing

## Observation Design

The agent accepts a dictionary observation:

- `map`: a local 2D grid encoded with a CNN
- `robot_pose`: a compact vector containing position and heading

The encoded map and pose vector are concatenated before being passed to the actor and critic heads.

## Public Demo Environment

The demo environment is intentionally small. It is not meant to reproduce the original assignment environment. Its purpose is to keep the PPO code runnable while avoiding publication of course-specific simulation assets.

