"""Push the arm off the circle, then save a picture and an animation of its recovery.

The arm is controlled by Koopman-MPC, using the trained model in models/.

Run from the project folder:
    python -m examples.push_recovery
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from kooparm import (
    CirclePath,
    Push,
    TwoLinkArm,
    measure_recovery,
    run_episode,
)
from kooparm.koopman import KoopmanModel
from kooparm.mpc import KoopmanMPC

ROOT = Path(__file__).parent.parent
DOCS, MODEL = ROOT / "docs", ROOT / "models" / "koopman.pt"
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, AXIS, GRID = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
PUSH = Push(start=2.0, duration=0.1, force=(0.0, -20.0))
TOLERANCE = 0.01  # the arm counts as "back" within 10 mm


def new_figure():
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for ax in (left, right):
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    left.set(xlabel="x (m)", ylabel="y (m)", aspect="equal", xlim=(-0.4, 0.8), ylim=(-0.7, 0.35))
    right.set(xlabel="Time (s)", ylabel="Distance from target (mm)")
    return fig, left, right


def save_picture(episode, result):
    fig, left, right = new_figure()
    since_push = episode.times >= PUSH.start - 1e-9
    recovering = since_push & (episode.times <= PUSH.start + result.time + 1e-9)
    left.plot(*episode.targets.T, color=INK, lw=1.2, ls=(0, (4, 4)), label="Planned circle")
    left.plot(*episode.tips[recovering].T, color=BLUE, lw=2, label="Tip, from push to recovery")
    start, back = episode.tips[recovering][0], episode.tips[recovering][-1]
    left.scatter(*start, s=70, color=ORANGE, ec="white", lw=2, zorder=3, label="Push begins")
    left.scatter(*back, s=70, color=BLUE, ec="white", lw=2, zorder=3, label="Back on the path")
    left.set_title("Pushed off, then back on", loc="left", weight="bold")
    left.legend(frameon=False, loc="upper left", fontsize=9)

    right.axvspan(PUSH.start, PUSH.start + PUSH.duration, color=ORANGE, alpha=0.25, lw=0)
    right.plot(episode.times, 1000 * episode.errors, color=BLUE, lw=2)
    right.axhline(1000 * TOLERANCE, color=MUTED, lw=1, ls=(0, (4, 4)))
    right.set(xlim=(1, 5), ylim=(0, 1000 * result.peak * 1.15))
    right.annotate("Push", (PUSH.start, 1000 * result.peak * 1.08), xytext=(-5, 0),
                   textcoords="offset points", ha="right")
    right.annotate(f"{1000 * TOLERANCE:.0f} mm tolerance", (5, 1000 * TOLERANCE), xytext=(0, 4),
                   textcoords="offset points", ha="right", color=MUTED)
    right.set_title(f"Back within {1000 * TOLERANCE:.0f} mm in {result.time:.2f} s",
                    loc="left", weight="bold")
    fig.savefig(DOCS / "push_recovery.png", dpi=150)
    plt.close(fig)


def save_animation(arm, episode, result):
    fig, left, right = new_figure()
    shown = np.flatnonzero((episode.times >= 1.0) & (episode.times <= 4.0))
    frames = shown[::2]  # every second step: 25 frames per second, real-time speed
    left.plot(*episode.targets.T, color=INK, lw=1.2, ls=(0, (4, 4)), label="Planned circle")
    links, = left.plot([], [], color=AXIS, lw=6, solid_capstyle="round", marker="o", ms=9,
                       mfc=MUTED, mec="white", mew=2, label="Arm")
    trail, = left.plot([], [], color=BLUE, lw=2, label="Path drawn by the tip")
    target, = left.plot([], [], "o", color=INK, ms=7, mec="white", mew=1.5, label="Moving target")
    left.legend(frameon=False, loc="upper left", fontsize=9)
    pushed_label = left.text(0.98, 0.97, "PUSH!", transform=left.transAxes, ha="right", va="top",
                             size=16, weight="bold", bbox=dict(fc="#fde3d6", ec=ORANGE, pad=5))
    line, = right.plot([], [], color=BLUE, lw=2)
    right.axvspan(PUSH.start, PUSH.start + PUSH.duration, color=ORANGE, alpha=0.25, lw=0)
    right.set(xlim=(1, 4), ylim=(0, 1000 * result.peak * 1.15))
    left.set_title("The arm follows the moving target", loc="left", weight="bold")
    right.set_title("Error jumps, then disappears", loc="left", weight="bold")

    def draw(i):
        elbow, tip = arm.joint_positions(episode.states[i, :2])
        links.set_data(*zip((0, 0), elbow, tip))
        trail.set_data(*episode.tips[shown[0] : i + 1].T)
        target.set_data(*episode.targets[i : i + 1].T)
        line.set_data(episode.times[shown[0] : i + 1], 1000 * episode.errors[shown[0] : i + 1])
        # Shown for longer than the 0.1 s push, so that people can see it.
        pushed_label.set_visible(PUSH.start <= episode.times[i] <= PUSH.start + 0.4)

    animation = FuncAnimation(fig, draw, frames=frames)
    animation.save(DOCS / "push_recovery.gif", writer=PillowWriter(fps=25), dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    arm, path = TwoLinkArm(), CirclePath()
    controller = KoopmanMPC(KoopmanModel.load(MODEL), arm, path)
    episode = run_episode(arm, controller, path, PUSH)
    result = measure_recovery(episode, PUSH, tolerance=TOLERANCE)
    DOCS.mkdir(exist_ok=True)
    save_picture(episode, result)
    save_animation(arm, episode, result)
    print(f"Peak error:    {1000 * result.peak:.1f} mm")
    print(f"RMSE:          {1000 * result.rmse:.1f} mm")
    print(f"Recovery time: {result.time:.2f} s")
    print(f"Saved push_recovery.png and push_recovery.gif in {DOCS}")
