"""Checks the recorded practice movements."""

import numpy as np

from kooparm import TwoLinkArm, collect_practice


def test_practice_data_is_recorded_correctly():
    arm = TwoLinkArm()
    data = collect_practice(arm, np.random.default_rng(0), episodes=3, steps=30)
    assert data.states.shape == (3, 31, 4)
    assert data.torques.shape == (3, 30, 2)
    assert data.samples == 90
    assert np.all(np.abs(data.torques) <= arm.max_torque)
    # Replaying the recorded torques must give the recorded states.
    arm.reset(q=data.states[1, 0, :2], dq=data.states[1, 0, 2:])
    replayed = [arm.step(torque) for torque in data.torques[1]]
    np.testing.assert_allclose(replayed, data.states[1, 1:], atol=1e-12)


def test_same_seed_gives_same_data():
    a, b = (collect_practice(TwoLinkArm(), np.random.default_rng(5), 2, 30) for _ in range(2))
    np.testing.assert_array_equal(a.states, b.states)
