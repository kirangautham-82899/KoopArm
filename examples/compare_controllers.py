"""Compare the controllers on the same random pushes.

Run from the project folder (takes about a minute):
    python -m examples.compare_controllers

Add a number to use fewer pushes, for a quick check. The default is 50.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")  # save to a file without opening a window
import matplotlib.pyplot as plt
import numpy as np
import torch

from kooparm import (
    CirclePath,
    ComputedTorqueController,
    Push,
    TwoLinkArm,
    measure_recovery,
    random_push,
    run_episode,
)
from kooparm.koopman import KoopmanModel
from kooparm.mpc import KoopmanMPC
from kooparm.ppo import PPOController
from kooparm.push import NORMAL, STRONG

ROOT = Path(__file__).parent.parent
MODELS, PICTURE = ROOT / "models", ROOT / "docs" / "comparison.png"
NAMES = ["Exact physics", "Koopman-MPC", "PPO"]
COLORS = ["#257de0", "#f47230", "#00b894"]
INK, MUTED, AXIS, GRID = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
SECONDS = 6.2
SEED = 0  # the settings were tuned on pushes from seed 50, so these are new
EXAMPLE = Push(start=2.0, duration=0.1, force=(0.0, -20.0))


def build(name):
    torch.set_num_threads(1)
    arm, path = TwoLinkArm(), CirclePath()
    if name == "Exact physics":
        return arm, path, ComputedTorqueController(arm)
    if name == "PPO":
        return arm, path, PPOController.load(MODELS / "ppo.npz", arm, path)
    return arm, path, KoopmanMPC(KoopmanModel.load(MODELS / "koopman.pt"), arm, path)


def test_pushes(job):
    name, pushes = job
    arm, path, controller = build(name)
    return [
        measure_recovery(run_episode(arm, controller, path, push, SECONDS), push) for push in pushes
    ]


def decision_time(name):
    """Average time to choose one torque (ms)."""
    arm, path, controller = build(name)
    state, reference = arm.reset(q=path.at(0).q), path.at(0)
    controller.torque(state, reference)  # the first call includes one-off work
    start = perf_counter()
    for _ in range(100):
        controller.torque(state, reference)
    return 10 * (perf_counter() - start)


def plot():
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS})
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    ax.axvspan(EXAMPLE.start, EXAMPLE.start + EXAMPLE.duration, color="#e7e7e7", lw=0)
    for name, color in zip(NAMES, COLORS):
        arm, path, controller = build(name)
        episode = run_episode(arm, controller, path, EXAMPLE, seconds=4)
        ax.plot(episode.times, 1000 * episode.errors, color=color, lw=2, label=name)
    ax.set(xlabel="Time (s)", ylabel="Distance from target (mm)", xlim=(1.8, 3.0))
    ax.set_ylim(bottom=0)
    ax.set_title("Recovery from the same 20 N push (grey band)", loc="left", weight="bold")
    ax.legend(frameon=False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    PICTURE.parent.mkdir(exist_ok=True)
    fig.savefig(PICTURE, dpi=150)


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    times = {name: decision_time(name) for name in NAMES}
    print(f"{count} random pushes of each strength. Errors in mm, time in s.")
    print(f"{'Pushes':16}{'Controller':16}{'RMSE':>8}{'Peak':>8}{'Time':>8}{'Recovered':>11}")
    with ProcessPoolExecutor(6) as pool:
        for label, strength in (("5 to 15 N", NORMAL), ("15 to 40 N", STRONG)):
            rng = np.random.default_rng(SEED)
            pushes = [random_push(rng, strength, start=(1.0, 4.0)) for _ in range(count)]
            for name in NAMES:
                parts = pool.map(test_pushes, [(name, pushes[i::6]) for i in range(6)])
                results = [result for part in parts for result in part]
                recovered = [r.time for r in results if r.time is not None]
                print(f"{label:16}{name:16}"
                      f"{1000 * np.mean([r.rmse for r in results]):8.1f}"
                      f"{1000 * np.mean([r.peak for r in results]):8.1f}"
                      f"{np.mean(recovered):8.2f}{len(recovered):>8}/{count}")
    for name, ms in times.items():
        print(f"{name}: {ms:.2f} ms to choose each torque (limit: {1000 * TwoLinkArm().dt:.0f} ms)")
    plot()
    print(f"Saved {PICTURE}")
