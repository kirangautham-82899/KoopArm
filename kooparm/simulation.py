"""Run one episode: a controller follows the path, with or without a push."""

from dataclasses import dataclass

import numpy as np

from kooparm.arm import TwoLinkArm
from kooparm.path import CirclePath
from kooparm.push import Push


@dataclass(frozen=True)
class Episode:
    """Everything recorded in one run. Row i of each array belongs to times[i]."""

    times: np.ndarray  # (s)
    states: np.ndarray  # joint angles and speeds
    tips: np.ndarray  # where the tip was (m)
    targets: np.ndarray  # where the tip should have been (m)
    torques: np.ndarray  # motor torques; one row fewer, as none follows the last state

    @property
    def errors(self) -> np.ndarray:
        """Distance between the tip and its moving target (m)."""
        return np.linalg.norm(self.tips - self.targets, axis=1)


def run_episode(
    arm: TwoLinkArm,
    controller,
    path: CirclePath,
    push: Push | None = None,
    seconds: float = 8.0,
    start_moving: bool = True,
) -> Episode:
    """Start on the path and follow it.

    controller: any object with `reset()` and `torque(state, reference)`.
    start_moving: start at the speed of the path. If False, start at rest.
    """
    controller.reset()
    steps = round(seconds / arm.dt)
    times = np.arange(steps + 1) * arm.dt
    references = [path.at(t) for t in times]

    first = references[0]
    states = [arm.reset(q=first.q, dq=first.dq if start_moving else (0.0, 0.0))]
    torques = []
    for t, reference in zip(times[:-1], references):
        # The controller is not told about the push. It only sees the arm move.
        torque = arm.clip_torque(controller.torque(states[-1], reference))
        states.append(arm.step(torque, push.at(t) if push else (0.0, 0.0)))
        torques.append(torque)

    return Episode(
        times=times,
        states=np.array(states),
        tips=np.array([arm.joint_positions(state[:2])[1] for state in states]),
        targets=np.array([reference.tip for reference in references]),
        torques=np.array(torques),
    )
