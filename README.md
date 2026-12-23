# KoopArm

**Robot-arm trajectory recovery: Deep Koopman-MPC vs PPO**

A simulated two-link robot arm follows a planned path, such as a circle. A sudden push knocks it off. This project compares two ways of bringing it back:

- **Deep Koopman-MPC** learns a model of how the arm moves, then plans with it.
- **PPO** (Proximal Policy Optimization) learns a control policy directly by trial and error.

> **Status: in progress.** The arm can follow a circle using a classical baseline controller. The push, the learned controllers and the results will be added as they are completed.

## Problem statement

A two-link robot arm is pushed off its planned path. Design a controller that returns it to the path with low tracking error, using as few training samples as possible.

This is difficult because the arm is nonlinear: the same motor torque has a different effect depending on the arm's position and speed, and the two links affect each other as they move.

## Research questions

1. Which controller tracks the path more accurately after a disturbance?
2. How many training samples does each controller need?

## How it works

```mermaid
flowchart LR
    R[Reference path] --> M[MPC<br/>chooses torques]
    K[Deep Koopman model<br/>predicts motion] --> M
    M -->|motor torques| A[Two-link arm<br/>simulator]
    D[Sudden push] --> A
    A -->|joint angles and velocities| M
```

The reference path moves with time. After a push, the arm must catch up with where it should be *now*, not return to the point where it was pushed.

### Deep Koopman model

A neural network encoder $\phi$ lifts the arm state $x$ into a space where the dynamics are approximately linear:

$$z_t = \phi(x_t), \qquad z_{t+1} \approx A z_t + B u_t$$

Here $x$ holds the joint angles and velocities, and $u$ holds the two joint torques.

### Koopman-MPC

At each step, Model Predictive Control uses the linear model to find the torques that best follow the path over a short horizon, within the torque limits. It applies the first torque, measures the arm again and repeats.

### PPO

PPO learns a policy that maps the arm state and the reference directly to torques. It is rewarded for staying close to the path.

## Planned evaluation

All controllers will face the same unseen pushes, under the same torque limits. A classical computed-torque controller serves as a baseline. It is given the arm's exact physics, which the learned controllers are not, so it shows what is possible with perfect knowledge.

| Measure | What it shows |
|---|---|
| RMSE after the push | Overall tracking accuracy |
| Peak error | How far the arm drifts |
| Recovery time | How quickly it returns to the path |
| Training samples | Simulator steps used, including Koopman data collection |

Experiments will be repeated over several random seeds.

## Roadmap

- [x] Two-link arm simulator
- [x] Reference path and baseline controller
- [ ] Disturbances, error measurement and animation
- [ ] Deep Koopman model
- [ ] Koopman-MPC controller
- [ ] PPO training
- [ ] Comparison of tracking error and training samples

## Getting started

Install the packages and run the tests:

```bash
pip install -r requirements.txt
python -m pytest
```

Make the arm draw a circle and save the picture below:

```bash
python -m examples.draw_circle
```

![The arm draws the planned circle, and its error drops quickly after starting from rest](docs/circle.png)

Move the arm yourself:

```python
from kooparm import TwoLinkArm

arm = TwoLinkArm()
arm.reset()                     # hanging straight down, at rest
state = arm.step([2.0, 0.5])    # shoulder and elbow torque (N m)
print(state)                    # two joint angles, then two joint speeds
```

## Planned tools

Python, PyTorch, Gymnasium, Stable-Baselines3, OSQP, NumPy, SciPy and Matplotlib.
