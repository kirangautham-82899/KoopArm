"""Checks that the planned circle is correct."""

import numpy as np
import pytest

from kooparm import ArmParams, CirclePath, TwoLinkArm

UNEVEN = ArmParams(l1=0.6, l2=0.4)
TIMES = np.linspace(0, 4, 41)


def test_joint_angles_put_the_tip_on_the_circle():
    path, arm = CirclePath(UNEVEN), TwoLinkArm(UNEVEN)
    for t in TIMES:
        ref = path.at(t)
        _, tip = arm.joint_positions(ref.q)
        np.testing.assert_allclose(tip, ref.tip, atol=1e-12)
        assert np.linalg.norm(tip - path.center) == pytest.approx(path.radius)


def test_speeds_and_accelerations_match_the_change_in_angles():
    path, h = CirclePath(UNEVEN), 1e-5
    for t in TIMES:
        before, now, after = path.at(t - h), path.at(t), path.at(t + h)
        np.testing.assert_allclose(now.dq, (after.q - before.q) / (2 * h), atol=1e-6)
        np.testing.assert_allclose(now.ddq, (after.dq - before.dq) / (2 * h), atol=1e-6)


def test_path_repeats_after_one_period():
    path = CirclePath()
    np.testing.assert_allclose(path.at(0.7).q, path.at(0.7 + path.period).q, atol=1e-12)


@pytest.mark.parametrize(
    "circle",
    [
        dict(center=(0.9, 0.0)),  # too far away
        dict(center=(0.1, 0.0)),  # goes around the shoulder
        dict(radius=0.0),
        dict(period=0.0),
    ],
)
def test_impossible_circles_are_rejected(circle):
    with pytest.raises(ValueError):
        CirclePath(**circle)
