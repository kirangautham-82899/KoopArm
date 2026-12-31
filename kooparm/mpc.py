"""Koopman-MPC: plans ahead with the learned model to bring the arm back to its path.

MPC means Model Predictive Control. At every time step it:
    1. uses the Koopman model to predict the next `horizon` steps,
    2. finds the torques that keep those steps closest to the path, within motor limits,
    3. applies only the first torque, then measures the arm and plans again.
"""

import numpy as np
import osqp
from scipy import sparse

from kooparm.arm import TwoLinkArm, nearest_turn
from kooparm.koopman import STATE_SIZE, TORQUE_SIZE, KoopmanModel
from kooparm.path import CirclePath, Reference


class KoopmanMPC:
    """It never uses the arm's true physics, only the model learned from data."""

    def __init__(
        self,
        model: KoopmanModel,
        arm: TwoLinkArm,
        path: CirclePath,
        horizon: int = 10,
        angle_weight: float = 100.0,
        speed_weight: float = 0.01,
        change_weight: float = 1e-5,
    ):
        """
        arm: used only for its motor limits and time step.
        horizon: how many steps to plan ahead.
        angle_weight, speed_weight: how much an error in angle or speed matters.
        change_weight: how much to avoid sudden changes in torque.

        The defaults were tuned on practice pushes, like those of the baseline.
        """
        self.model, self.path, self.horizon = model, path, horizon
        self.dt, self.max_torque = arm.dt, arm.max_torque
        self.A, self.T = model.rule()
        self.state_scale = model.state_scale.double().numpy()
        self.weights = np.repeat([angle_weight, speed_weight], 2)
        # D @ plan gives the change in torque from each step to the next.
        size = horizon * TORQUE_SIZE
        self.D = np.eye(size) - np.eye(size, k=-TORQUE_SIZE)
        self.change_weight = change_weight
        self.reset()

    def reset(self) -> None:
        """Forget the previous plan."""
        self.plan = np.zeros((self.horizon, TORQUE_SIZE))
        self.last_torque = None

    def torque(self, state, reference: Reference) -> np.ndarray:
        state = np.concatenate([nearest_turn(state[:2], reference.q), state[2:]])
        # Begin from the previous plan, moved forward by one step.
        guess = np.vstack([self.plan[1:], self.plan[-1:]])
        states, effect = self._predict(state, guess)
        targets = [self.path.at(reference.t + (k + 1) * self.dt) for k in range(self.horizon)]
        errors = np.array([np.concatenate([r.q, r.dq]) for r in targets]) - states

        # Choose the change to the guess that minimises the cost. The predicted states are
        # guess + effect * change, so this is a quadratic program: one bowl-shaped problem
        # with a single best answer.
        weighted = effect * np.tile(self.weights, self.horizon)[:, None]
        torque_steps = self.D @ guess.ravel()
        if self.last_torque is None:
            torque_steps[:TORQUE_SIZE] = 0  # the first torque has nothing to change from
        else:
            torque_steps[:TORQUE_SIZE] -= self.last_torque
        H = weighted.T @ effect + self.change_weight * self.D.T @ self.D
        g = -weighted.T @ errors.ravel() + self.change_weight * self.D.T @ torque_steps
        limit = np.tile(self.max_torque, self.horizon)
        change = self._solve(H, g, -limit - guess.ravel(), limit - guess.ravel())

        self.plan = np.clip(guess + change.reshape(guess.shape), -self.max_torque, self.max_torque)
        self.last_torque = self.plan[0].copy()
        return self.last_torque.copy()

    def _predict(self, state, torques):
        """Predict the states for these torques, and how changing each torque changes them.

        Returns states (horizon, 4) and effect (horizon * 4, horizon * 2).
        """
        z = self.model.encode(state)
        dz = np.zeros((len(z), torques.size))  # how z depends on every torque in the plan
        states, effect = [], []
        for k, u in enumerate(torques):
            B = self.T @ z
            # B depends on z, so a change in z also changes what the torque does.
            dz = (self.A + np.tensordot(u, self.T, axes=(0, 1))) @ dz
            dz[:, k * TORQUE_SIZE : (k + 1) * TORQUE_SIZE] += B
            z = self.A @ z + B @ u
            states.append(self.model.decode(z))
            effect.append(dz[:STATE_SIZE] * self.state_scale[:, None])
        return np.array(states), np.vstack(effect)

    @staticmethod
    def _solve(H, g, low, high) -> np.ndarray:
        """Minimise 0.5 x'Hx + g'x with low <= x <= high."""
        solver = osqp.OSQP()
        solver.setup(
            sparse.csc_matrix(np.triu(H)), g, sparse.identity(len(g), format="csc"), low, high,
            verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=4000,
        )
        result = solver.solve(raise_error=False)
        if result.info.status_val not in (
            osqp.SolverStatus.OSQP_SOLVED, osqp.SolverStatus.OSQP_SOLVED_INACCURATE
        ):
            return np.clip(0.0, low, high)  # keep the previous plan
        return result.x
