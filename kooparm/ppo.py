"""PPO: learns by trial and reward which torques bring the arm back to its path.

PPO means Proximal Policy Optimization. Unlike Koopman-MPC, it never predicts or plans. It
practises millions of times, and slowly shifts towards the torques that earned more reward.

    ArmBatch        moves many arms at once, because PPO needs a lot of practice
    ArmPractice     the "game" PPO plays: follow the circle while being pushed
    train_ppo       plays the game and learns
    PPOController   uses what was learned, like any other controller
"""

from pathlib import Path

import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

from kooparm.arm import ArmParams, TwoLinkArm, nearest_turn
from kooparm.path import CirclePath, Reference
from kooparm.push import NORMAL, STRONG

PREVIEW = (5, 10)  # PPO also sees where the path goes this many steps ahead, as MPC does


class ArmBatch:
    """The same physics as TwoLinkArm.step, for many arms at once. Tested to be identical."""

    def __init__(self, arm: TwoLinkArm):
        self.arm = arm

    def step(self, states, torques, pushes) -> np.ndarray:
        """states (n, 4), torques (n, 2) and tip forces (n, 2). Returns the new states."""
        limit = self.arm.max_torque
        torques = np.clip(torques, -limit, limit)
        h = self.arm.dt / self.arm.substeps
        x = states.T
        u, f = torques.T, pushes.T
        for _ in range(self.arm.substeps):
            k1 = self._derivative(x, u, f)
            k2 = self._derivative(x + h / 2 * k1, u, f)
            k3 = self._derivative(x + h / 2 * k2, u, f)
            k4 = self._derivative(x + h * k3, u, f)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x.T

    def _derivative(self, x, torque, push):
        p: ArmParams = self.arm.params
        q1, q2, w1, w2 = x
        s1, c1, s2, c2 = np.sin(q1), np.cos(q1), np.sin(q2), np.cos(q2)
        s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)

        # Torques at the shoulder and elbow: motors, push, moving links, gravity, friction.
        h = p.m2 * p.l1 * p.l2 / 2 * s2
        push_elbow = p.l2 * (-s12 * push[0] + c12 * push[1])
        push_shoulder = p.l1 * (-s1 * push[0] + c1 * push[1]) + push_elbow
        gravity_elbow = p.m2 * p.gravity * p.l2 / 2 * c12
        gravity_shoulder = (p.m1 / 2 + p.m2) * p.gravity * p.l1 * c1 + gravity_elbow
        t1 = torque[0] + push_shoulder + h * (2 * w1 * w2 + w2**2) - gravity_shoulder - p.friction * w1
        t2 = torque[1] + push_elbow - h * w1**2 - gravity_elbow - p.friction * w2

        # Solve M * acceleration = torque for the 2 x 2 mass matrix M.
        m22 = p.m2 * p.l2**2 / 3
        coupling = p.m2 * p.l1 * p.l2 / 2 * c2
        m12 = m22 + coupling
        m11 = p.m1 * p.l1**2 / 3 + p.m2 * p.l1**2 + m22 + 2 * coupling
        det = m11 * m22 - m12**2
        return np.stack([w1, w2, (m22 * t1 - m12 * t2) / det, (m11 * t2 - m12 * t1) / det])


def observe(states, q, dq, future_q) -> np.ndarray:
    """What PPO sees, scaled to similar sizes.

    states (n, 4), path angles q and speeds dq now (n, 2), and path angles later:
    a list of (n, 2), one for each entry of PREVIEW.
    """
    angles, speeds = nearest_turn(states[:, :2], q), states[:, 2:]
    parts = [
        angles - [-1.5, 1.8],  # roughly the middle of the circle
        speeds / 3,
        (q - angles) * 5,
        (dq - speeds) / 3,
        *[(later - angles) * 2 for later in future_q],
    ]
    return np.clip(np.concatenate(parts, axis=1), -10, 10).astype(np.float32)


OBSERVATION_SIZE = 8 + 2 * len(PREVIEW)


class ArmPractice(VecEnv):
    """Many arms practising at the same time, in the form that Stable-Baselines3 expects.

    Each try lasts 4 s. The arm starts somewhere on or near the circle, and is pushed once
    at a random moment. The reward is higher the closer the tip is to its moving target.
    """

    def __init__(self, arm: TwoLinkArm, path: CirclePath, count: int = 64, seed: int = 0,
                 smoothness: float = 0.02):
        self.batch, self.count = ArmBatch(arm), count
        self.length = round(4.0 / arm.dt)
        self.push_steps = round(0.1 / arm.dt)
        self.smoothness = smoothness
        self.rng = np.random.default_rng(seed)
        self.max_torque = arm.max_torque
        # Work out the path once. Practice uses this table instead of recalculating it.
        self.circle = round(path.period / arm.dt)
        if not np.isclose(self.circle * arm.dt, path.period):
            raise ValueError("one circle must take a whole number of time steps")
        table = [path.at(i * arm.dt) for i in range(self.circle)]
        self.path_q = np.array([r.q for r in table])
        self.path_dq = np.array([r.dq for r in table])
        self.path_tip = np.array([r.tip for r in table])

        self.states = np.zeros((count, 4))
        self.last_action = np.zeros((count, 2))
        self.age = np.zeros(count, dtype=int)
        self.start = np.zeros(count, dtype=int)
        self.push_at = np.zeros(count, dtype=int)
        self.push_force = np.zeros((count, 2))
        super().__init__(
            count,
            spaces.Box(-10, 10, (OBSERVATION_SIZE,), np.float32),
            spaces.Box(-1, 1, (2,), np.float32),
        )

    def _restart(self, which) -> None:
        n = len(which)
        rng = self.rng
        self.age[which] = 0
        # Begin at different moments, so that the arms do not all finish together.
        self.start[which] = rng.integers(self.circle, size=n)
        # Some tries begin almost on the path and others far from it.
        distance = rng.uniform(0, 1, (n, 1)) ** 2
        place = self.start[which]
        self.states[which, :2] = self.path_q[place] + distance * rng.uniform(-0.6, 0.6, (n, 2))
        self.states[which, 2:] = self.path_dq[place] + distance * rng.uniform(-4, 4, (n, 2))
        self.push_at[which] = rng.integers(self.length - 50, size=n)
        size, angle = rng.uniform(NORMAL[0], STRONG[1], n), rng.uniform(0, 2 * np.pi, n)
        self.push_force[which] = np.stack([size * np.cos(angle), size * np.sin(angle)], axis=1)
        self.last_action[which] = 0

    def _observe(self) -> np.ndarray:
        now = self.start + self.age
        later = [self.path_q[(now + k) % self.circle] for k in PREVIEW]
        now = now % self.circle
        return observe(self.states, self.path_q[now], self.path_dq[now], later)

    def reset(self) -> np.ndarray:
        self._restart(np.arange(self.count))
        return self._observe()

    def step_async(self, actions) -> None:
        self.actions = np.clip(actions, -1, 1)

    def step_wait(self):
        pushed = (self.age >= self.push_at) & (self.age < self.push_at + self.push_steps)
        force = self.push_force * pushed[:, None]
        self.states = self.batch.step(self.states, self.actions * self.max_torque, force)
        self.age += 1

        _, tips = self.batch.arm.joint_positions(self.states[:, :2].T)
        targets = self.path_tip[(self.start + self.age) % self.circle]
        error = np.linalg.norm(tips.T - targets, axis=1)
        change = np.square(self.actions - self.last_action).sum(axis=1)
        # The first part guides the arm from far away. The second rewards being very close.
        reward = -2 * error + np.exp(-error / 0.02) - self.smoothness * change
        # On the first step there is no earlier torque to compare with.
        reward += self.smoothness * change * (self.age == 1)
        self.last_action = self.actions.copy()

        done = self.age >= self.length
        observation, infos = self._observe(), [{} for _ in range(self.count)]
        if done.any():
            finished = np.flatnonzero(done)
            for i in finished:
                # The try ended because time ran out, not because the arm failed.
                infos[i] = {"terminal_observation": observation[i], "TimeLimit.truncated": True}
            self._restart(finished)
            observation = self._observe()
        return observation, reward.astype(np.float32), done, infos

    def close(self) -> None:
        pass

    # Stable-Baselines3 requires these, but this project does not use them.
    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * len(self._get_indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))


def train_ppo(
    arm: TwoLinkArm, path: CirclePath, samples: int = 2_000_000, seed: int = 0, callback=None,
    count: int = 64, steps: int = 128, batch_size: int = 1024, epochs: int = 10,
    learning_rate: float = 5e-4, gamma: float = 0.97, hidden: int = 128, smoothness: float = 0.02,
) -> PPO:
    """Practise for this many simulator steps, summed over all the arms."""
    model = PPO(
        "MlpPolicy", ArmPractice(arm, path, count, seed, smoothness), seed=seed, device="cpu",
        n_steps=steps, batch_size=batch_size, n_epochs=epochs, gamma=gamma, gae_lambda=0.95,
        learning_rate=lambda left: learning_rate * max(left, 0.05),  # smaller steps near the end
        policy_kwargs={"net_arch": [hidden, hidden], "log_std_init": -1.0},
    )
    return model.learn(samples, callback=callback)


class PPOController:
    """Chooses torques with a trained PPO network. It uses NumPy only, so it is quick."""

    def __init__(self, layers, arm: TwoLinkArm, path: CirclePath):
        """layers: a list of (weights, biases), one pair for each layer of the network."""
        self.layers, self.path = layers, path
        self.dt, self.max_torque = arm.dt, arm.max_torque

    @classmethod
    def from_training(cls, model: PPO, arm: TwoLinkArm, path: CirclePath) -> "PPOController":
        network = [*model.policy.mlp_extractor.policy_net, model.policy.action_net]
        layers = [
            (layer.weight.detach().double().numpy().copy(), layer.bias.detach().double().numpy().copy())
            for layer in network if hasattr(layer, "weight")
        ]
        return cls(layers, arm, path)

    def reset(self) -> None:
        """Nothing to forget: each decision uses only the current state."""

    def act(self, observation) -> np.ndarray:
        """The network: turns observations (n, size) into torques (n, 2)."""
        x = observation
        for weights, biases in self.layers[:-1]:
            x = np.tanh(x @ weights.T + biases)
        weights, biases = self.layers[-1]
        return np.clip(x @ weights.T + biases, -1, 1) * self.max_torque

    def torque(self, state, reference: Reference) -> np.ndarray:
        later = [self.path.at(reference.t + k * self.dt).q[None] for k in PREVIEW]
        seen = observe(np.asarray(state)[None], reference.q[None], reference.dq[None], later)
        return self.act(seen)[0]

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for i, (weights, biases) in enumerate(self.layers):
            arrays[f"weights{i}"], arrays[f"biases{i}"] = weights, biases
        np.savez(path, **arrays)

    @classmethod
    def load(cls, file, arm: TwoLinkArm, path: CirclePath) -> "PPOController":
        with np.load(file) as saved:
            count = len(saved.files) // 2
            layers = [(saved[f"weights{i}"], saved[f"biases{i}"]) for i in range(count)]
        return cls(layers, arm, path)
