"""Checks the Koopman-MPC controller, using the trained model in models/."""

from pathlib import Path

import numpy as np
import pytest

from kooparm import CirclePath, Push, TwoLinkArm, measure_recovery, run_episode
from kooparm.koopman import KoopmanModel
from kooparm.mpc import KoopmanMPC

MODEL = Path(__file__).parent.parent / "models" / "koopman.pt"


@pytest.fixture
def setup():
    arm, path = TwoLinkArm(), CirclePath()
    return arm, path, KoopmanMPC(KoopmanModel.load(MODEL), arm, path)


def test_follows_the_circle(setup):
    arm, path, controller = setup
    assert run_episode(arm, controller, path, seconds=4).errors.max() < 0.005  # 5 mm


def test_recovers_from_a_strong_push(setup):
    arm, path, controller = setup
    push = Push(start=0.5, duration=0.1, force=(0.0, -30.0))
    episode = run_episode(arm, controller, path, push, seconds=2.5)
    result = measure_recovery(episode, push)
    assert result.peak > 0.05
    assert result.time is not None and result.time < 1.0
    assert np.all(np.abs(episode.torques) <= arm.max_torque)


def test_predicted_effect_of_each_torque_is_correct(setup):
    """Compare the calculated effect with actually changing each torque slightly."""
    _, path, controller = setup
    state = np.concatenate([path.at(0).q, path.at(0).dq])
    plan = np.random.default_rng(0).uniform(-3, 3, (controller.horizon, 2))
    _, effect = controller._predict(state, plan)
    for i in range(plan.size):
        nudge = np.zeros(plan.size)
        nudge[i] = 1e-4
        after, _ = controller._predict(state, plan + nudge.reshape(plan.shape))
        before, _ = controller._predict(state, plan - nudge.reshape(plan.shape))
        np.testing.assert_allclose(effect[:, i], (after - before).ravel() / 2e-4, atol=1e-6)


def test_solver_finds_the_best_answer_within_the_limits():
    # Without limits the best answer is (3, -1). The limit holds the first value at 2.
    x = KoopmanMPC._solve(np.diag([2.0, 4.0]), np.array([-6.0, 4.0]), np.full(2, -2.0), np.full(2, 2.0))
    np.testing.assert_allclose(x, [2.0, -1.0], atol=1e-3)


def test_reset_makes_runs_repeatable(setup):
    arm, path, controller = setup
    first, second = (run_episode(arm, controller, path, seconds=0.4).states for _ in range(2))
    np.testing.assert_array_equal(first, second)
