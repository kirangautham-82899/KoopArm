"""Controllers: they look at the arm and choose the motor torques."""

import numpy as np

from kooparm.arm import TwoLinkArm
from kooparm.path import Reference


class ComputedTorqueController:
    """Classical baseline that uses the exact physics equation of the arm.

    It chooses the acceleration that would shrink the error, then uses the physics
    equation to find the torque that produces it. It learns nothing from data: it is
    given the true physics, which the learned controllers are not.
    """

    def __init__(self, arm: TwoLinkArm, kp: float = 1600.0, kd: float = 80.0):
        """
        kp: how strongly to correct a position error.
        kd: how strongly to correct a speed error.
        kd = 2 * sqrt(kp) corrects quickly without overshooting.

        The defaults were tuned on practice pushes: they are about the strongest that do
        not make the torques jerky. Stronger ones (kp = 2500) shake the motors.
        """
        self.arm = arm
        self.kp = kp
        self.kd = kd

    def reset(self) -> None:
        """Nothing to forget: each decision uses only the current state."""

    def torque(self, state, reference: Reference) -> np.ndarray:
        q, dq = state[:2], state[2:]
        # Wrap the angle error so that the arm always turns the short way round.
        error = (reference.q - q + np.pi) % (2 * np.pi) - np.pi
        ddq = reference.ddq + self.kp * error + self.kd * (reference.dq - dq)
        arm = self.arm
        torque = (
            arm.mass_matrix(q) @ ddq
            + arm.coriolis(q, dq)
            + arm.gravity_torque(q)
            + arm.params.friction * dq
        )
        return arm.clip_torque(torque)
