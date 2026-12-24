"""Checks the Deep Koopman model."""

from pathlib import Path

import numpy as np
import pytest
import torch

from kooparm import TwoLinkArm, collect_practice
from kooparm.koopman import KoopmanModel, train_koopman

SAVED_MODEL = Path(__file__).parent.parent / "models" / "koopman.pt"


@pytest.fixture(scope="module")
def data():
    return collect_practice(TwoLinkArm(), np.random.default_rng(0), episodes=40)


@pytest.fixture(scope="module")
def unseen():
    return collect_practice(TwoLinkArm(), np.random.default_rng(1), episodes=20)


@pytest.fixture(scope="module")
def model(data):
    return train_koopman(data, horizon=5, updates=300)


def angle_error(model, data, steps):
    predicted = model.predict(data.states[:, 0], data.torques[:, :steps])
    return np.sqrt(np.mean((predicted[:, -1, :2] - data.states[:, steps, :2]) ** 2))


def test_training_beats_guessing_that_nothing_moves(model, unseen):
    still = np.sqrt(np.mean((unseen.states[:, 5, :2] - unseen.states[:, 0, :2]) ** 2))
    assert angle_error(model, unseen, 5) < 0.3 * still


def test_z_holds_the_state_and_ends_in_one(model, unseen):
    state = unseen.states[0, 0]
    z = model.encode(state)
    assert z.shape == (model.size,)
    assert z[-1] == 1
    np.testing.assert_allclose(model.decode(z), state, atol=1e-5)


@pytest.mark.parametrize("bilinear", [True, False])
def test_matrices_give_the_same_answer_as_predict(data, unseen, bilinear):
    """The controller will use A and B(z), so they must agree with the trained model."""
    model = train_koopman(data, horizon=5, updates=20, bilinear=bilinear)
    state, torques = unseen.states[0, 0], unseen.torques[0, :5]
    z = model.encode(state)
    for torque in torques:
        A, B = model.matrices(z)
        z = A @ z + B @ torque
    expected = model.predict(state[None], torques[None])[0, -1]
    np.testing.assert_allclose(model.decode(z), expected, atol=1e-4)


def test_effect_of_a_torque_depends_on_the_pose_only_when_bilinear(model, data, unseen):
    def B_in_two_poses(m):
        return [m.matrices(m.encode(unseen.states[i, 0]))[1] for i in (0, 1)]

    assert not np.allclose(*B_in_two_poses(model))
    fixed = train_koopman(data, horizon=5, updates=20, bilinear=False)
    np.testing.assert_array_equal(*B_in_two_poses(fixed))


def test_saving_and_loading_changes_nothing(model, unseen, tmp_path):
    model.save(tmp_path / "model.pt")
    loaded = KoopmanModel.load(tmp_path / "model.pt")
    before, after = (m.predict(unseen.states[:, 0], unseen.torques) for m in (model, loaded))
    np.testing.assert_array_equal(before, after)


def test_same_seed_gives_same_model(data):
    a, b = (train_koopman(data, horizon=5, updates=5, seed=3) for _ in range(2))
    torch.testing.assert_close(a.A_learned, b.A_learned)


def test_horizon_longer_than_an_episode_is_rejected(data):
    with pytest.raises(ValueError):
        train_koopman(data, horizon=51)


def test_saved_model_predicts_well(unseen):
    model = KoopmanModel.load(SAVED_MODEL)
    assert angle_error(model, unseen, 10) < 0.1  # rad, 0.2 s ahead
