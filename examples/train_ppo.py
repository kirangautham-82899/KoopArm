"""Train PPO by trial and reward, and save what it learned.

Run from the project folder (takes several minutes):
    python -m examples.train_ppo
"""

from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from kooparm import CirclePath, TwoLinkArm, measure_recovery, random_push, run_episode
from kooparm.ppo import PPOController, train_ppo
from kooparm.push import STRONG

MODEL = Path(__file__).parent.parent / "models" / "ppo.npz"
REPORT_AT = [25_000, 50_000, 100_000, 200_000, 500_000, 1_000_000, 1_500_000]


def typical_error(controller, arm, path, pushes=8):
    """Average RMSE after strong pushes (mm). These pushes are not the ones used in the comparison."""
    rng, errors = np.random.default_rng(50), []
    for _ in range(pushes):
        push = random_push(rng, STRONG, start=(1, 2))
        episode = run_episode(arm, controller, path, push, seconds=4.2)
        errors.append(1000 * measure_recovery(episode, push).rmse)
    return np.mean(errors)


class Report(BaseCallback):
    """Print the progress now and then."""

    def __init__(self, arm, path):
        super().__init__()
        self.arm, self.path, self.waiting = arm, path, list(REPORT_AT)

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.waiting and self.num_timesteps >= self.waiting[0]:
            self.waiting = [n for n in self.waiting if n > self.num_timesteps]
            controller = PPOController.from_training(self.model, self.arm, self.path)
            error = typical_error(controller, self.arm, self.path)
            print(f"{self.num_timesteps:>10,} samples: RMSE {error:7.1f} mm", flush=True)


if __name__ == "__main__":
    arm, path = TwoLinkArm(), CirclePath()
    model = train_ppo(arm, path, callback=Report(arm, path))
    controller = PPOController.from_training(model, arm, path)
    print(f"{model.num_timesteps:>10,} samples: RMSE {typical_error(controller, arm, path):7.1f} mm")
    controller.save(MODEL)
    print(f"Saved {MODEL}")
