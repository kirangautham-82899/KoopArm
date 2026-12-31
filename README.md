# KoopArm

**Robot-arm trajectory recovery: Deep Koopman-MPC vs PPO**

A simulated two-link robot arm follows a planned path, such as a circle. A sudden push knocks it off. This project compares two ways of bringing it back:

- **Deep Koopman-MPC** learns a model of how the arm moves, then plans with it.
- **PPO** (Proximal Policy Optimization) learns a control policy directly by trial and error.

**Main result:** Koopman-MPC gave a good result with 5,000 training samples, and PPO needed 352,256, about 70 times more. With enough training, PPO was slightly more accurate and more reliable. [See the results.](#results)

Below, Koopman-MPC brings the arm back after a push:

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

## Evaluation

All controllers face the same unseen pushes, under the same torque limits. A classical computed-torque controller serves as a strong benchmark. It is given the arm's exact physics, which the learned controllers are not.

| Measure | What it shows |
|---|---|
| RMSE after the push | Typical error in the 2 s after the push begins |
| Peak error | How far the arm is knocked away from its target |
| Recovery time | Time from the push until the error stays below 10 mm |
| Training samples | Simulator steps used, including Koopman data collection |

## Results

### Error against training samples

Each method was trained 5 times at every point, and each trained controller was tested on the same 60 strong pushes (15 to 40 N).

![Koopman-MPC reaches a low error with far fewer samples than PPO](docs/sample_efficiency.png)

| Method | Training samples | Average RMSE | Best to worst | Recovered |
|---|---|---|---|---|
| Exact physics | none | 33.1 mm | | 60/60 |
| **Koopman-MPC** | 1,000 | 78.5 mm | 48.5 to 127.7 mm | 289/300 |
| **Koopman-MPC** | 2,500 | 42.3 mm | 32.4 to 51.1 mm | 299/300 |
| **Koopman-MPC** | 5,000 | 39.3 mm | 33.2 to 48.9 mm | 300/300 |
| **Koopman-MPC** | 10,000 | 39.2 mm | 33.1 to 54.5 mm | 300/300 |
| **Koopman-MPC** | 20,000 | 36.6 mm | 32.7 to 45.0 mm | 300/300 |
| **Koopman-MPC** | 50,000 | 38.4 mm | 32.0 to 54.1 mm | 299/300 |
| **PPO** | 32,768 | 602.3 mm | 578.0 to 626.3 mm | 0/300 |
| **PPO** | 57,344 | 563.9 mm | 531.8 to 590.9 mm | 0/300 |
| **PPO** | 106,496 | 295.4 mm | 181.4 to 418.3 mm | 11/300 |
| **PPO** | 204,800 | 87.9 mm | 63.6 to 115.7 mm | 298/300 |
| **PPO** | 352,256 | 40.5 mm | 36.7 to 44.8 mm | 300/300 |
| **PPO** | 507,904 | 33.2 mm | 31.8 to 35.6 mm | 300/300 |
| **PPO** | 1,007,616 | 31.6 mm | 30.5 to 34.1 mm | 300/300 |
| **PPO** | 2,007,040 | 30.4 mm | 30.0 to 30.9 mm | 300/300 |

A result counts as "good" if the arm recovers from every push and the average RMSE is at most 1.5 times that of the exact-physics controller (49.7 mm). This rule was fixed before the experiment.

**What this shows**

- **Koopman-MPC needs far less data.** It first gave a good result with 5,000 samples. PPO first did so with 352,256, about 70 times more.
- **PPO is slightly more accurate after a lot of practice.** It reached 30.4 mm with about 2,000,000 samples. The best average for Koopman-MPC was 36.6 mm, with 20,000.
- **PPO is more reliable.** From 352,256 samples, it recovered from every push in all 5 trainings. Koopman-MPC did so at 5,000, 10,000 and 20,000 samples, but missed 1 of 300 at 50,000.

**Notes**

- An earlier version of this experiment treated an arm that had spun a full turn as if it were far from its target. This made Koopman-MPC and PPO try to unwind the turn. The problem was found by studying the failures on these same pushes. It was fixed for all controllers, and the whole experiment was repeated.
- The 50,000-sample point was added after seeing the first results, to check whether more data would help.
- Training again gives slightly different numbers, because the result depends on the package versions and the number of processor threads.

### Comparison of the saved controllers

One trained controller of each kind is saved in `models/`. Average over 50 random pushes of each strength, each lasting 0.1 s:

| Push | Controller | RMSE | Peak error | Recovery time | Recovered |
|---|---|---|---|---|---|
| 5 to 15 N | Exact physics | 2.8 mm | 14.0 mm | 0.09 s | 50/50 |
| 5 to 15 N | **Koopman-MPC** | 2.9 mm | 12.2 mm | 0.06 s | 50/50 |
| 5 to 15 N | **PPO** | 2.2 mm | 10.8 mm | 0.05 s | 50/50 |
| 15 to 40 N | Exact physics | 38.1 mm | 158.2 mm | 0.25 s | 50/50 |
| 15 to 40 N | **Koopman-MPC** | 46.8 mm | 174.0 mm | 0.26 s | 50/50 |
| 15 to 40 N | **PPO** | 36.5 mm | 154.4 mm | 0.23 s | 50/50 |

![All three controllers recover from the same push in a similar time](docs/comparison.png)

Here Koopman-MPC used 20,000 training samples and PPO about 2,000,000. PPO also practised with pushes, while the Koopman model learned only from random movements. All controllers were tuned on a separate set of pushes. The simulation has perfect sensors and no delays, so a real arm would need gentler settings.

## Roadmap

- [x] Two-link arm simulator
- [x] Reference path and baseline controller
- [x] Disturbances, error measurement and animation
- [x] Deep Koopman model
- [x] Koopman-MPC controller
- [x] PPO training
- [x] Comparison of tracking error and training samples

## Getting started

You need Python 3.10 or newer. The project is tested with Python 3.11.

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

Repeat the full experiment (about 30 minutes), or add `--plot` to only redraw the graph from the saved results:

```bash
python -m examples.sample_efficiency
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
