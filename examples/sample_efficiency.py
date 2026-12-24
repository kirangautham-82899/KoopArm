"""How much practice does each method need? The main result of this project.

Trains Koopman-MPC and PPO several times with different amounts of practice, and tests all
of them on the same strong pushes.

Run from the project folder:
    python -m examples.sample_efficiency          all the training (about 30 minutes)
    python -m examples.sample_efficiency --plot   only redraw the graph from saved results

Results are saved after every training run, so an interrupted experiment can be continued.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to a file without opening a window
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import FuncFormatter
from stable_baselines3.common.callbacks import BaseCallback

from kooparm import (
    CirclePath,
    ComputedTorqueController,
    TwoLinkArm,
    collect_practice,
    measure_recovery,
    random_push,
    run_episode,
)
from kooparm.koopman import train_koopman
from kooparm.mpc import KoopmanMPC
from kooparm.ppo import PPOController, train_ppo
from kooparm.push import STRONG

ROOT = Path(__file__).parent.parent
RESULTS, PICTURE = ROOT / "results" / "sample_efficiency.json", ROOT / "docs" / "sample_efficiency.png"
KOOPMAN_SAMPLES = [1_000, 2_500, 5_000, 10_000, 20_000, 50_000]
PPO_SAMPLES = [25_000, 50_000, 100_000, 200_000, 350_000, 500_000, 1_000_000, 2_000_000]
SEEDS = [1, 2, 3, 4, 5]  # each training is repeated with different random numbers
PUSHES, PUSH_SEED = 60, 2026  # new pushes: not used for tuning or in earlier results
GOOD = 1.5  # "good" means every arm recovers, with at most 1.5 times the exact-physics error
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, AXIS, GRID = "#191919", "#666666", "#c2c2c2", "#e7e7e7"


def test(controller, arm, path):
    """Average RMSE (mm) and number of recoveries on the test pushes."""
    rng, results = np.random.default_rng(PUSH_SEED), []
    for _ in range(PUSHES):
        push = random_push(rng, STRONG, start=(1.0, 2.0))
        results.append(measure_recovery(run_episode(arm, controller, path, push, 4.2), push))
    return {
        "rmse": 1000 * float(np.mean([r.rmse for r in results])),
        "recovered": sum(r.time is not None for r in results),
    }


class TestAlongTheWay(BaseCallback):
    """Tests PPO each time it reaches one of the sample counts."""

    def __init__(self, arm, path):
        super().__init__()
        self.arm, self.path, self.waiting, self.rows = arm, path, list(PPO_SAMPLES), []

    def _on_step(self):
        return True

    def check(self):
        if self.waiting and self.num_timesteps >= self.waiting[0]:
            self.waiting = [n for n in self.waiting if n > self.num_timesteps]
            controller = PPOController.from_training(self.model, self.arm, self.path)
            self.rows.append({"samples": self.num_timesteps, **test(controller, self.arm, self.path)})

    _on_rollout_start = _on_training_end = check


def run(job):
    """One training run. Returns one row for each sample count that was tested."""
    method, seed, samples = job
    torch.set_num_threads(3)
    arm, path = TwoLinkArm(), CirclePath()
    if method == "Exact physics":
        rows = [{"samples": 0, **test(ComputedTorqueController(arm), arm, path)}]
    elif method == "Koopman-MPC":
        data = collect_practice(arm, np.random.default_rng(seed), episodes=samples // 50)
        model = train_koopman(data, seed=seed)
        rows = [{"samples": data.samples, **test(KoopmanMPC(model, arm, path), arm, path)}]
    else:
        progress = TestAlongTheWay(arm, path)
        train_ppo(arm, path, samples=samples, seed=seed, callback=progress)
        rows = progress.rows
    return [{"method": method, "seed": seed, "target": samples, **row} for row in rows]


def run_all():
    rows = json.loads(RESULTS.read_text()) if RESULTS.exists() else []
    finished = {(row["method"], row["seed"], row["target"]) for row in rows}
    jobs = [("Exact physics", 0, 0)]
    jobs += [("PPO", seed, PPO_SAMPLES[-1]) for seed in SEEDS]
    jobs += [("Koopman-MPC", seed, samples) for samples in KOOPMAN_SAMPLES for seed in SEEDS]
    jobs = [job for job in jobs if job not in finished]
    RESULTS.parent.mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        for done, future in enumerate(as_completed([pool.submit(run, job) for job in jobs]), 1):
            rows += future.result()
            rows.sort(key=lambda row: (row["method"], row["samples"], row["seed"]))
            RESULTS.write_text(json.dumps(rows, indent=1) + "\n")
            print(f"{done}/{len(jobs)} training runs finished", flush=True)


def summarise(rows):
    """For each method: a list of (samples, average, best and worst RMSE, recoveries, tests)."""
    summary = {}
    for method in ("Koopman-MPC", "PPO"):
        mine = [row for row in rows if row["method"] == method]
        summary[method] = []
        for samples in sorted({row["samples"] for row in mine}):
            group = [row for row in mine if row["samples"] == samples]
            errors = [row["rmse"] for row in group]
            recovered = sum(row["recovered"] for row in group)
            summary[method].append(
                (samples, np.mean(errors), min(errors), max(errors), recovered, len(group) * PUSHES)
            )
    return summary


def report(rows):
    exact = next(row for row in rows if row["method"] == "Exact physics")
    print(f"Exact physics: RMSE {exact['rmse']:.1f} mm. 'Good' is up to {GOOD * exact['rmse']:.1f} mm.")
    print(f"{'Method':14}{'Samples':>11}{'RMSE (mm)':>11}{'Best':>8}{'Worst':>8}{'Recovered':>12}")
    for method, points in summarise(rows).items():
        for samples, mean, best, worst, recovered, tests in points:
            print(f"{method:14}{samples:>11,}{mean:11.1f}{best:8.1f}{worst:8.1f}{recovered:>8}/{tests}")
        good = [p[0] for p in points if p[1] <= GOOD * exact["rmse"] and p[4] == p[5]]
        print(f"  Fewest samples that gave a good result: {f'{good[0]:,}' if good else 'none'}")


def plot(rows):
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS})
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    for (method, points), color in zip(summarise(rows).items(), (ORANGE, AQUA)):
        samples, mean, best, worst, *_ = zip(*points)
        ax.fill_between(samples, best, worst, color=color, alpha=0.2, lw=0)
        ax.plot(samples, mean, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=method)
    exact = next(row["rmse"] for row in rows if row["method"] == "Exact physics")
    ax.axhline(exact, color=BLUE, lw=1.5, ls=(0, (4, 4)), label="Exact physics (no training)")
    ax.set(xscale="log", yscale="log", xlabel="Training samples (simulator steps)",
           ylabel="RMSE after a strong push (mm)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.set_yticks([30, 50, 100, 200, 500, 1000])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax.minorticks_off()
    ax.set_title("Error against training samples", loc="left", weight="bold")
    ax.legend(frameon=False, title=f"Average of {len(SEEDS)} trainings (band: best to worst)",
              alignment="left")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    PICTURE.parent.mkdir(exist_ok=True)
    fig.savefig(PICTURE, dpi=150)


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        run_all()
    saved = json.loads(RESULTS.read_text())
    report(saved)
    plot(saved)
    print(f"Saved {PICTURE}")
