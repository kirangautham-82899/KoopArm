"""Checks that the baseline controller can follow the circle."""

import numpy as np

from kooparm import CirclePath, ComputedTorqueController, TwoLinkArm


def tip_errors(q_offset, seconds):
    """Follow the circle and return the tip's distance from its target at each step (m)."""
    arm, path = TwoLinkArm(), CirclePath()
    controller = ComputedTorqueController(arm)
    start = path.at(0)
    state = arm.reset(q=start.q + q_offset, dq=start.dq)
    errors = []
    for i in range(round(seconds / arm.dt)):
        state = arm.step(controller.torque(state, path.at(i * arm.dt)))
        _, tip = arm.joint_positions()
        errors.append(np.linalg.norm(tip - path.at((i + 1) * arm.dt).tip))
    return np.array(errors)


def test_follows_the_circle_when_started_on_it():
    assert tip_errors(q_offset=np.zeros(2), seconds=8).max() < 0.002  # 2 mm


def test_returns_to_the_circle_when_started_off_it():
    errors = tip_errors(q_offset=np.array([0.3, -0.3]), seconds=4)
    assert errors[0] > 0.05  # really did start off the circle
    assert errors[-50:].max() < 0.002  # the last second is back on it


def test_torque_stays_within_the_limits():
    arm, path = TwoLinkArm(), CirclePath()
    far_away = np.array([2.0, -2.0, 5.0, -5.0])
    torque = ComputedTorqueController(arm).torque(far_away, path.at(0))
    assert np.all(np.abs(torque) <= arm.max_torque)
