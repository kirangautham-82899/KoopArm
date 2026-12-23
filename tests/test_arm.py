"""Checks that the simulated arm obeys the laws of physics."""

import numpy as np
import pytest

from kooparm import ArmParams, TwoLinkArm

NO_TORQUE = np.zeros(2)
HANGING = np.array([-np.pi / 2, 0.0])
# Different lengths and masses, so that mixing up the two links would be caught.
UNEVEN = dict(l1=0.6, l2=0.4, m1=1.5, m2=0.7)


def test_energy_is_conserved_without_friction_or_motors():
    arm = TwoLinkArm(ArmParams(**UNEVEN, friction=0.0))
    arm.reset(q=(0.3, 0.8), dq=(1.0, -2.0))
    start = arm.energy()
    for _ in range(500):  # 10 seconds
        arm.step(NO_TORQUE)
        assert arm.energy() == pytest.approx(start, abs=1e-3)


def test_hanging_arm_stays_at_rest():
    arm = TwoLinkArm()
    arm.reset(q=HANGING)
    for _ in range(250):
        arm.step(NO_TORQUE)
    np.testing.assert_allclose(arm.state, [*HANGING, 0, 0], atol=1e-9)


def test_friction_makes_the_arm_settle_hanging_down():
    arm = TwoLinkArm(ArmParams(friction=0.5))
    arm.reset(q=(-0.8, 0.5))
    energy = arm.energy()
    for _ in range(1500):  # 30 seconds
        arm.step(NO_TORQUE)
        assert arm.energy() <= energy + 1e-9
        energy = arm.energy()
    np.testing.assert_allclose(arm.state, [*HANGING, 0, 0], atol=1e-3)


def test_torque_is_limited():
    arm = TwoLinkArm()
    np.testing.assert_array_equal(arm.clip_torque([1000, -1000]), [20, -10])

    arm.reset()
    too_strong = arm.step([1000, -1000])
    arm.reset()
    at_limit = arm.step([20, -10])
    np.testing.assert_array_equal(too_strong, at_limit)


def test_gravity_torque_holds_the_arm_still():
    arm = TwoLinkArm(ArmParams(**UNEVEN))
    q = np.array([0.4, 0.6])
    arm.reset(q=q)
    # A short time, because holding a raised arm is a balance that slowly drifts.
    for _ in range(25):
        arm.step(arm.gravity_torque(q))
    np.testing.assert_allclose(arm.state, [*q, 0, 0], atol=1e-6)


def test_kinetic_energy_matches_adding_up_small_pieces():
    """Check the mass matrix independently, by slicing each rod into tiny pieces."""
    p = ArmParams(**UNEVEN, gravity=0.0)  # no gravity, so energy() is only kinetic
    arm = TwoLinkArm(p)
    q, dq = np.array([0.5, -1.1]), np.array([1.3, 0.7])
    eps, n = 1e-6, 2000
    along = (np.arange(n) + 0.5) / n

    def pieces(angles):
        elbow, tip = arm.joint_positions(angles)
        return np.outer(along, elbow), elbow + np.outer(along, tip - elbow)

    before, after = pieces(q - eps * dq), pieces(q + eps * dq)
    expected = sum(
        0.5 * mass / n * np.sum(((b - a) / (2 * eps)) ** 2)
        for mass, a, b in zip((p.m1, p.m2), before, after)
    )
    assert arm.energy(np.array([*q, *dq])) == pytest.approx(expected, rel=1e-5)


def test_wrong_inputs_are_rejected():
    arm = TwoLinkArm()
    with pytest.raises(ValueError):
        arm.step([1.0])
    with pytest.raises(ValueError):
        arm.reset(q=(0.0,))
    with pytest.raises(ValueError):
        TwoLinkArm(dt=0)
