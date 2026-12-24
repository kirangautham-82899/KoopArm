"""Draw two circles with the baseline controller and save a picture.

Run from the project folder:
    python -m examples.draw_circle
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to a file without opening a window
import matplotlib.pyplot as plt

from kooparm import CirclePath, ComputedTorqueController, TwoLinkArm, run_episode

OUTPUT = Path(__file__).parent.parent / "docs" / "circle.png"
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e7e7e7"


def plot(arm, episode):
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#c2c2c2"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")

    elbow, tip = arm.joint_positions()
    left.plot(*zip((0, 0), elbow, tip), color="#c2c2c2", lw=6, solid_capstyle="round",
              marker="o", ms=9, mfc=MUTED, mec="white", mew=2, label="Arm (final position)")
    left.plot(*episode.tips.T, color=BLUE, lw=2, label="Path drawn by the tip")
    left.plot(*episode.targets.T, color=INK, lw=1.2, ls=(0, (4, 4)), label="Planned circle")
    left.set(xlabel="x (m)", ylabel="y (m)", aspect="equal", xlim=(-0.1, 0.8), ylim=(-0.72, 0.28))
    left.set_title("The arm draws the circle", loc="left", weight="bold")
    left.legend(frameon=False, loc="upper left", fontsize=9)

    right.plot(episode.times, 1000 * episode.errors, color=BLUE, lw=2)
    right.set(xlabel="Time (s)", ylabel="Distance from target (mm)", xlim=(0, episode.times[-1]))
    right.set_ylim(bottom=0)
    right.set_title("It starts at rest, then catches up", loc="left", weight="bold")

    for ax in (left, right):
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, dpi=150)


if __name__ == "__main__":
    arm, path = TwoLinkArm(), CirclePath()
    controller = ComputedTorqueController(arm)
    episode = run_episode(arm, controller, path, seconds=2 * path.period, start_moving=False)
    plot(arm, episode)
    second_circle = episode.times >= path.period
    print(f"Largest error while catching up: {1000 * episode.errors.max():.1f} mm")
    print(f"Largest error in the second circle: {1000 * episode.errors[second_circle].max():.2f} mm")
    print(f"Saved {OUTPUT}")
