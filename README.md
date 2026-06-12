# PPO RL Navigation Agent

A public reinforcement learning portfolio project implementing a PPO agent for continuous-control navigation.

This repository is a sanitized version of an academic RL project. The course-specific navigation level, MuJoCo scene files, tutorial material, and instructor-provided assets are intentionally not included. The published code focuses on the PPO implementation and a small generic demo environment.

## Project Highlights

- PPO training loop implemented in PyTorch.
- Actor-critic architecture for continuous actions.
- CNN encoder for local map observations.
- Pose vector fusion with visual features.
- Generalized Advantage Estimation.
- PPO clipped policy objective.
- TensorBoard logging.
- Lightweight Gymnasium-compatible demo environment.

## Tech Stack

- Python
- PyTorch
- Gymnasium
- NumPy
- TensorBoard
- Tyro

## Repository Structure

```text
.
├── src/
│   ├── ppo_agent.py     # PPO training loop and neural network agent
│   └── demo_env.py      # Small public demo environment
├── docs/
│   └── notes.md
├── requirements.txt
└── README.md
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run a short CPU-friendly training session:

```bash
python src/ppo_agent.py --cuda false --total-timesteps 8192
```

Run a longer session:

```bash
python src/ppo_agent.py --total-timesteps 100000
```

View TensorBoard logs:

```bash
tensorboard --logdir runs
```

## Why The Original Environment Is Not Included

The original project used a course-specific simulated navigation level. To keep this repository public-safe, the following files are excluded:

- assignment/tutorial material
- instructor-provided or course-specific level files
- MuJoCo XML scene and robot assets from the original archive
- generated binaries and local tool downloads

The included `GridNavigationEnv` is only a minimal replacement so the PPO agent can be read and executed without publishing the original level.

## What This Demonstrates

- Understanding of policy-gradient reinforcement learning.
- Ability to adapt PPO to structured observations.
- Neural network design for mixed map/vector inputs.
- Training instrumentation and reproducibility basics.
- Careful separation between personal implementation work and non-public course assets.
