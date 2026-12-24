"""Checks the error measurements, and that the baseline recovers from pushes."""

import numpy as np
import pytest

from kooparm import (
    CirclePath,
    ComputedTorqueController,
    Episode,
    Push,
    TwoLinkArm,
    measure_recovery,
    random_push,
    run_episode,
)

PUSH = Push(start=1.0, duration=0.1, force=(0.0, -12.0))


def made_up_episode(errors):
    """An episode with chosen errors, one every 0.1 s, so the right answers are known."""
    n = len(errors)
    tips = np.column_stack([errors, np.zeros(n)])
    return Episode(np.arange(n) * 0.1, np.zeros((n, 4)), tips, np.zeros((n, 2)), np.zeros((n - 1, 2)))


def test_measurements_match_a_hand_calculation():
    # The large error before the push must be ignored. The arm dips back within
    # tolerance at 1.3 s, but is only back for good at 1.5 s.
    errors = [0.5] * 10 + [0.0, 0.03, 0.04, 0.005, 0.02, 0.005] + [0.0] * 5
    result = measure_recovery(made_up_episode(errors), PUSH, window=1.0, tolerance=0.01)
    assert result.peak == pytest.approx(0.04)
    assert result.time == pytest.approx(0.5)
    assert result.rmse == pytest.approx(np.sqrt(0.00295 / 11))


def test_recovery_time_when_never_out_or_never_back():
    assert measure_recovery(made_up_episode([0.0] * 21), PUSH, window=1.0).time == 0.0
    assert measure_recovery(made_up_episode([0.5] * 21), PUSH, window=1.0).time is None


def test_window_must_fit_in_the_episode():
    with pytest.raises(ValueError):
        measure_recovery(made_up_episode([0.0] * 15), PUSH, window=1.0)


def test_baseline_recovers_from_random_pushes():
    arm, path = TwoLinkArm(), CirclePath()
    controller = ComputedTorqueController(arm)
    rng = np.random.default_rng(0)
    for _ in range(10):
        push = random_push(rng, strength=(15, 40), start=(0.5, 1.5))
        episode = run_episode(arm, controller, path, push, seconds=4)
        result = measure_recovery(episode, push)
        assert result.peak > 0.01  # the push really did knock it off
        assert result.time is not None and result.time < 1.0


def test_push_changes_nothing_before_it_begins():
    arm, path = TwoLinkArm(), CirclePath()
    controller = ComputedTorqueController(arm)
    calm = run_episode(arm, controller, path, seconds=2)
    pushed = run_episode(arm, controller, path, PUSH, seconds=2)
    np.testing.assert_array_equal(calm.states[:51], pushed.states[:51])
    assert not np.allclose(calm.states[51], pushed.states[51])
