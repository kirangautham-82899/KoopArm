"""An arm that has spun a full turn is in the same place, so it needs the same torque."""

from pathlib import Path

import numpy as np
import pytest

from kooparm import CirclePath, ComputedTorqueController, TwoLinkArm
from kooparm.koopman import KoopmanModel
from kooparm.mpc import KoopmanMPC
from kooparm.ppo import PPOController

MODELS = Path(__file__).parent.parent / "models"
BUILD = {
    "Exact physics": lambda arm, path: ComputedTorqueController(arm),
    "Koopman-MPC": lambda arm, path: KoopmanMPC(KoopmanModel.load(MODELS / "koopman.pt"), arm, path),
    "PPO": lambda arm, path: PPOController.load(MODELS / "ppo.npz", arm, path),
}


@pytest.mark.parametrize("name", BUILD)
@pytest.mark.parametrize("turns", [(1, 0), (-2, 0), (0, 1), (3, -1)])
def test_full_turns_do_not_change_the_torque(name, turns):
    arm, path = TwoLinkArm(), CirclePath()
    controller, reference = BUILD[name](arm, path), path.at(0.5)
    state = np.concatenate([reference.q + [0.02, -0.03], reference.dq])
    expected = controller.torque(state, reference)
    controller.reset()
    spun = state + 2 * np.pi * np.array([*turns, 0, 0])
    np.testing.assert_allclose(controller.torque(spun, reference), expected, atol=1e-2)
