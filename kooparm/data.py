"""Collect practice movements for the Koopman model to learn from."""

from dataclasses import dataclass

import numpy as np

from kooparm.arm import TwoLinkArm

# The joint angles to practise in (rad). They cover the default circle, plus room around
# it for the arm being pushed away.
ANGLE_LOW = np.array([-2.4, 0.7])
ANGLE_HIGH = np.array([-0.6, 2.9])


@dataclass(frozen=True)
class PracticeData:
    """Recorded movements. Each episode is one short, separate movement."""

    states: np.ndarray  # (episodes, steps + 1, 4)
    torques: np.ndarray  # (episodes, steps, 2)

    @property
    def samples(self) -> int:
        """Number of simulator steps used. This is the training cost to compare with PPO."""
        return self.torques.shape[0] * self.torques.shape[1]


def collect_practice(
    arm: TwoLinkArm, rng: np.random.Generator, episodes: int, steps: int = 50
) -> PracticeData:
    """Move the arm around with partly random torques and record what happens.

    A weak spring pulls the arm towards random angles, which keeps it near the useful
    region at useful speeds. It does not use the arm's physics, so the model gets no
    hidden help.
    """
    spring, damper = np.array([12.0, 4.0]), np.array([3.0, 1.0])
    all_states, all_torques = [], []
    for _ in range(episodes):
        states = [arm.reset(q=rng.uniform(ANGLE_LOW, ANGLE_HIGH), dq=rng.uniform(-3, 3, 2))]
        torques = []
        for i in range(steps):
            if i % 25 == 0:
                goal = rng.uniform(ANGLE_LOW, ANGLE_HIGH)
            if i % 5 == 0:
                noise = rng.uniform(-0.3, 0.3, 2) * arm.max_torque
            q, dq = states[-1][:2], states[-1][2:]
            torque = arm.clip_torque(spring * (goal - q) - damper * dq + noise)
            states.append(arm.step(torque))
            torques.append(torque)
        all_states.append(states)
        all_torques.append(torques)
    return PracticeData(np.array(all_states), np.array(all_torques))
