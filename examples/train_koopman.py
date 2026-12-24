"""Train the Deep Koopman model, compare it with simpler ones, and save it.

Run from the project folder (takes a few minutes):
    python -m examples.train_koopman
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to a file without opening a window
import matplotlib.pyplot as plt
import numpy as np
import torch

from kooparm import (
    CirclePath,
    ComputedTorqueController,
    TwoLinkArm,
    collect_practice,
    random_push,
    run_episode,
)
from kooparm.koopman import train_koopman

ROOT = Path(__file__).parent.parent
MODEL, PICTURE = ROOT / "models" / "koopman.pt", ROOT / "docs" / "koopman_prediction.png"
STEPS = 20  # how far ahead to predict: 20 steps is 0.4 s
MODELS = {
    "Plain linear": dict(features=0, bilinear=False),
    "Koopman, fixed B": dict(bilinear=False),
    "Koopman, pose-dependent B": dict(),
}
COLORS = ["#257de0", "#f47230", "#00b894"]
INK, MUTED, AXIS, GRID = "#191919", "#666666", "#c2c2c2", "#e7e7e7"


def recoveries(arm, pushes=40, seed=999):
    """Pieces of real recoveries from pushes. None of this is used for training."""
    path, rng = CirclePath(), np.random.default_rng(seed)
    # A gentle controller, so that the arm really moves away and the test is not too easy.
    controller = ComputedTorqueController(arm, kp=100, kd=20)
    states, torques = [], []
    for _ in range(pushes):
        push = random_push(rng, start=(0.2, 3.8))
        episode = run_episode(arm, controller, path, push, seconds=5)
        # Begin once the push has ended: no model could know about the push itself.
        after = int(np.ceil((push.start + push.duration) / arm.dt - 1e-6))
        for first in (after, after + 5, after + 10):
            states.append(episode.states[first : first + STEPS + 1])
            torques.append(episode.torques[first : first + STEPS])
    return np.array(states), np.array(torques)


def tip_error(arm, model, states, torques):
    """Typical (RMS) error of the predicted tip position, for each step ahead (mm)."""
    predicted = model.predict(states[:, 0], torques)
    _, guess = arm.joint_positions(np.moveaxis(predicted[..., :2], -1, 0))
    _, truth = arm.joint_positions(np.moveaxis(states[:, 1:, :2], -1, 0))
    return 1000 * np.sqrt(((guess - truth) ** 2).sum(0).mean(0))


def train(data, options):
    torch.set_num_threads(4)
    return train_koopman(data, **options)


def plot(arm, errors):
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS})
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    seconds = np.arange(1, STEPS + 1) * arm.dt
    for (name, error), color in zip(errors.items(), COLORS):
        ax.plot(seconds, error, color=color, lw=2)
        ax.annotate(f"{name}: {error[-1]:.0f} mm", (seconds[-1], error[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center")
    ax.set(xlabel="How far ahead the model predicts (s)", ylabel="Error in predicted tip position (mm)",
           xlim=(0, seconds[-1]))
    ax.set_ylim(bottom=0)
    ax.set_title("Letting B depend on the pose gives the best predictions", loc="left", weight="bold")
    ax.grid(color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    PICTURE.parent.mkdir(exist_ok=True)
    fig.savefig(PICTURE, dpi=150)


if __name__ == "__main__":
    arm = TwoLinkArm()
    data = collect_practice(arm, np.random.default_rng(0), episodes=400)
    print(f"Collected {data.samples} training samples. Training {len(MODELS)} models...")
    with ProcessPoolExecutor(len(MODELS)) as pool:
        models = dict(zip(MODELS, pool.map(train, [data] * len(MODELS), MODELS.values())))

    states, torques = recoveries(arm)
    errors = {name: tip_error(arm, model, states, torques) for name, model in models.items()}
    print("Error in predicted tip position (mm), on recoveries never used in training:")
    print(f"{'steps ahead':28}" + "".join(f"{n:8}" for n in (1, 5, 10, 20)))
    for name, error in errors.items():
        print(f"{name:28}" + "".join(f"{error[n - 1]:8.1f}" for n in (1, 5, 10, 20)))
    plot(arm, errors)
    models["Koopman, pose-dependent B"].save(MODEL)
    print(f"Saved {MODEL} and {PICTURE}")
