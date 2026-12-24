"""Checks the PPO training environment and the trained controller in models/."""

from pathlib import Path

import numpy as np
import pytest

from kooparm import ArmParams, CirclePath, Push, TwoLinkArm, measure_recovery, run_episode
from kooparm.ppo import ArmBatch, ArmPractice, PPOController, train_ppo

MODEL = Path(__file__).parent.parent / "models" / "ppo.npz"


@pytest.fixture
def world():
    return TwoLinkArm(), CirclePath()


def test_many_arms_move_exactly_like_one_arm():
    """PPO must practise on the same physics that every controller is tested on."""
    arm = TwoLinkArm(ArmParams(l1=0.6, l2=0.4, m1=1.5, m2=0.7))
    rng = np.random.default_rng(0)
    states, torques = rng.uniform(-3, 3, (20, 4)), rng.uniform(-30, 30, (20, 2))
    pushes = rng.uniform(-40, 40, (20, 2))
    one_by_one = []
    for state, torque, push in zip(states, torques, pushes):
        arm.reset(q=state[:2], dq=state[2:])
        one_by_one.append(arm.step(torque, push))
    np.testing.assert_allclose(ArmBatch(arm).step(states, torques, pushes), one_by_one, atol=1e-10)


def test_each_try_lasts_4_seconds_and_has_one_push(world):
    practice = ArmPractice(*world, count=3)
    practice.reset()
    pushed = np.zeros(3, dtype=int)
    for i in range(200):
        pushed += (practice.age >= practice.push_at) & (practice.age < practice.push_at + 5)
        _, _, done, infos = practice.step(np.zeros((3, 2)))
        assert done.all() == (i == 199)
    np.testing.assert_array_equal(pushed, 5)
    assert all(info["TimeLimit.truncated"] and "terminal_observation" in info for info in infos)
    np.testing.assert_array_equal(practice.age, 0)  # the next try has begun


def test_reward_is_higher_closer_to_the_target(world):
    rewards = []
    for offset in (0.0, 0.05, 0.5):
        practice = ArmPractice(*world, count=1)
        practice.reset()
        practice.push_at[:] = 100
        place = practice.start[0]
        practice.states[0] = np.concatenate([practice.path_q[place] + offset, practice.path_dq[place]])
        rewards.append(practice.step(np.zeros((1, 2)))[1][0])
    assert rewards[0] > rewards[1] > rewards[2]


def test_circle_must_fit_the_time_step():
    with pytest.raises(ValueError):
        ArmPractice(TwoLinkArm(), CirclePath(period=4.01))


def test_controller_sees_and_does_the_same_as_in_training(world):
    arm, path = world
    model = train_ppo(arm, path, samples=512, count=4, steps=64, batch_size=64, epochs=1)
    controller = PPOController.from_training(model, arm, path)
    practice = ArmPractice(arm, path, count=5)
    seen = practice.reset()
    expected = model.predict(seen, deterministic=True)[0] * arm.max_torque
    for i in range(5):
        torque = controller.torque(practice.states[i], path.at(practice.start[i] * arm.dt))
        np.testing.assert_allclose(torque, expected[i], atol=1e-4)


def test_saving_and_loading_changes_nothing(world, tmp_path):
    controller = PPOController.load(MODEL, *world)
    controller.save(tmp_path / "copy.npz")
    copy = PPOController.load(tmp_path / "copy.npz", *world)
    state, reference = np.array([-1.5, 1.8, 0.2, -0.1]), world[1].at(0.5)
    np.testing.assert_array_equal(controller.torque(state, reference), copy.torque(state, reference))


def test_trained_ppo_follows_the_circle_and_recovers(world):
    arm, path = world
    controller = PPOController.load(MODEL, arm, path)
    push = Push(start=1.0, duration=0.1, force=(0.0, -30.0))
    episode = run_episode(arm, controller, path, push, seconds=3)
    assert episode.errors[:51].max() < 0.005  # 5 mm before the push
    result = measure_recovery(episode, push)
    assert result.peak > 0.05
    assert result.time is not None and result.time < 1.0
    assert np.all(np.abs(episode.torques) <= arm.max_torque)
