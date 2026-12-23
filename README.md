# Robot-Arm Trajectory Recovery: Deep Koopman-MPC vs PPO

A simulated two-link robot arm follows a planned path, such as a circle. A sudden push knocks it off. This project compares two ways of bringing it back:

- **Deep Koopman-MPC** learns a model of how the arm moves, then plans with it.
- **PPO** (Proximal Policy Optimization) learns a control policy directly by trial and error.

> **Status: in progress.** The project is at the design stage. Code and results will be added as they are completed.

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

All controllers will face the same unseen pushes, under the same torque limits. A simple classical controller will serve as a baseline.

| Measure | What it shows |
|---|---|
| RMSE after the push | Overall tracking accuracy |
| Peak error | How far the arm drifts |
| Recovery time | How quickly it returns to the path |
| Training samples | Simulator steps used, including Koopman data collection |

Experiments will be repeated over several random seeds.

## Roadmap

- [ ] Two-link arm simulator, reference path and disturbances
- [ ] Baseline controller
- [ ] Deep Koopman model
- [ ] Koopman-MPC controller
- [ ] PPO training
- [ ] Comparison of tracking error and training samples

## Planned tools

Python, PyTorch, Gymnasium, Stable-Baselines3, OSQP, NumPy, SciPy and Matplotlib.

## Author

**Kiran Gautham**, M.Tech Data Science, Amrita Vishwa Vidyapeetham

Course project for Reinforcement Learning (Project 20).
