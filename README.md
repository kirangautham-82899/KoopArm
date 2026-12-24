# KoopArm

**Robot-arm trajectory recovery: Deep Koopman-MPC vs PPO**

A simulated two-link robot arm follows a planned path, such as a circle. A sudden push knocks it off. This project compares two ways of bringing it back:

- **Deep Koopman-MPC** learns a model of how the arm moves, then plans with it.
- **PPO** (Proximal Policy Optimization) learns a control policy directly by trial and error.

> **Status: in progress.** Koopman-MPC (shown below) and PPO can both follow a circle and recover from pushes. The final comparison of training samples will be added next.

![The arm follows the circle, is pushed off, and returns to the moving target](docs/push_recovery.gif)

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

A neural network encoder $\phi$ lifts the arm state $x$ into a longer list of numbers $z$ that changes in an almost linear way:

$$z_t = \phi(x_t), \qquad z_{t+1} \approx A z_t + B(z_t)\, u_t$$

Here $x$ holds the joint angles and velocities, and $u$ holds the two joint torques.

The matrix $B$ depends on $z$ because the same torque moves the arm differently in each pose. This is called a *bilinear* Koopman model. With a fixed $B$, the predictions were much worse:

| Error in predicted tip position | 0.02 s ahead | 0.1 s ahead | 0.2 s ahead | 0.4 s ahead |
|---|---|---|---|---|
| Plain linear model | 6.6 mm | 31.7 mm | 74.4 mm | 179.4 mm |
| Koopman, fixed $B$ | 8.3 mm | 22.3 mm | 38.7 mm | 106.0 mm |
| **Koopman, pose-dependent $B$** | **1.3 mm** | **3.6 mm** | **6.6 mm** | **16.4 mm** |

![The pose-dependent Koopman model has the lowest prediction error](docs/koopman_prediction.png)

Each model was trained on the same 20,000 simulator steps (400 s of random practice movements). The errors were measured on recoveries from pushes that were not used for training.

### Koopman-MPC

At each step, Model Predictive Control uses the Koopman model to find the torques that best follow the path over a short horizon, within the torque limits. It applies the first torque, measures the arm again and repeats. It plans 10 steps (0.2 s) ahead, and solves each plan with OSQP in about 3 ms, well within the 20 ms time step.

### PPO

PPO learns a policy that maps the arm state and the reference directly to torques. It is rewarded for staying close to the path. It practises on many arms at once, each pushed at a random moment, and it sees the path up to 0.2 s ahead, as MPC does.

PPO needs a lot of practice before it becomes useful. This is the RMSE after strong pushes during one training run:

| Training samples | 32,768 | 106,496 | 204,800 | 507,904 | 1,007,616 | 2,007,040 |
|---|---|---|---|---|---|---|
| RMSE | 634.5 mm | 356.3 mm | 55.8 mm | 30.4 mm | 29.1 mm | 27.8 mm |

These are the 8 pushes used for tuning, so the numbers are not directly comparable with the results below.

## Planned evaluation

All controllers will face the same unseen pushes, under the same torque limits. A classical computed-torque controller serves as a strong benchmark. It is given the arm's exact physics, which the learned controllers are not.

| Measure | What it shows |
|---|---|
| RMSE after the push | Typical error in the 2 s after the push begins |
| Peak error | How far the arm is knocked away from its target |
| Recovery time | Time from the push until the error stays below 10 mm |
| Training samples | Simulator steps used, including Koopman data collection |

Experiments will be repeated over several random seeds.

### Results so far

Average over 50 random pushes of each strength, each lasting 0.1 s:

| Push | Controller | RMSE | Peak error | Recovery time | Recovered |
|---|---|---|---|---|---|
| 5 to 15 N | Exact physics | 2.8 mm | 14.0 mm | 0.09 s | 50/50 |
| 5 to 15 N | **Koopman-MPC** | 2.9 mm | 12.2 mm | 0.06 s | 50/50 |
| 5 to 15 N | **PPO** | 2.3 mm | 11.3 mm | 0.06 s | 50/50 |
| 15 to 40 N | Exact physics | 38.1 mm | 158.2 mm | 0.25 s | 50/50 |
| 15 to 40 N | **Koopman-MPC** | 46.8 mm | 174.0 mm | 0.26 s | 50/50 |
| 15 to 40 N | **PPO** | 38.0 mm | 157.3 mm | 0.24 s | 50/50 |

![All three controllers recover from the same push in a similar time](docs/comparison.png)

PPO is a little more accurate, but it used about 2,000,000 training samples, 100 times more than the 20,000 of Koopman-MPC. PPO also practised with pushes, while the Koopman model learned only from random movements. All controllers were tuned on a separate set of pushes. The simulation has perfect sensors and no delays, so a real arm would need gentler settings.

## Roadmap

- [x] Two-link arm simulator
- [x] Reference path and baseline controller
- [x] Disturbances, error measurement and animation
- [x] Deep Koopman model
- [x] Koopman-MPC controller
- [x] PPO training
- [ ] Comparison of tracking error and training samples

## Getting started

Install the packages and run the tests:

```bash
pip install -r requirements.txt
python -m pytest
```

Push the arm, let Koopman-MPC bring it back, and save the animation at the top of this page:

```bash
python -m examples.push_recovery
```

Compare the controllers on the same pushes (takes about a minute):

```bash
python -m examples.compare_controllers
```

Collect practice data and train the Koopman model (takes a few minutes). A trained model is already saved in `models/`:

```bash
python -m examples.train_koopman
```

Train PPO (takes several minutes). A trained one is already saved in `models/`:

```bash
python -m examples.train_ppo
```

Make the arm draw a circle without a push:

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

## Tools

Python, PyTorch, Gymnasium, Stable-Baselines3, OSQP, NumPy, SciPy and Matplotlib.
