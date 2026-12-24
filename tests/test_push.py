"""Checks that the push acts on the arm correctly."""

import numpy as np
import pytest

from kooparm import ArmParams, Push, TwoLinkArm, random_push


def test_push_is_only_active_for_its_duration():
    push = Push(start=1.0, duration=0.1, force=(3.0, -4.0))
    active = [i for i in range(100) if push.at(i * 0.02).any()]
    assert active == [50, 51, 52, 53, 54]
    np.testing.assert_array_equal(push.at(1.0), [3.0, -4.0])


def test_random_push_lasts_the_same_number_of_steps_whenever_it_starts():
    rng = np.random.default_rng(0)
    for _ in range(100):
        push = random_push(rng)
        assert sum(push.at(i * 0.02).any() for i in range(400)) == 5


def test_random_pushes_are_repeatable_and_in_range():
    first = [random_push(np.random.default_rng(7)) for _ in range(2)]
    assert first[0] == first[1]
    rng = np.random.default_rng(1)
    for _ in range(100):
        push = random_push(rng, strength=(5, 15), start=(1, 5))
        assert 5 <= np.linalg.norm(push.force) <= 15
        assert 1 <= push.start <= 5


def test_push_adds_the_right_energy():
    """The energy gained must equal the work done: force times distance moved by the tip."""
    arm = TwoLinkArm(ArmParams(l1=0.6, l2=0.4, m1=1.5, m2=0.7, friction=0.0))
    arm.reset(q=(0.3, 0.8), dq=(0.5, -0.4))
    force = np.array([6.0, -9.0])
    energy, tip = arm.energy(), arm.joint_positions()[1]
    for _ in range(25):
        arm.step([0, 0], push=force)
    work = force @ (arm.joint_positions()[1] - tip)
    assert abs(work) > 0.1
    assert arm.energy() - energy == pytest.approx(work, abs=1e-4)


def test_wrong_pushes_are_rejected():
    with pytest.raises(ValueError):
        Push(start=-1, duration=0.1, force=(1, 0))
    with pytest.raises(ValueError):
        Push(start=1, duration=0, force=(1, 0))
    with pytest.raises(ValueError):
        TwoLinkArm().step([0, 0], push=[1.0])
