"""Deep Koopman model: predicts how the arm moves, using simple matrix rules.

The arm's real motion is nonlinear. A neural network adds extra quantities to the state,
chosen so that the longer list z changes in an almost linear way:

    z = [scaled state, network(scaled state), 1]
    z_next = A z + B(z) u

The state is the first part of z, so reading the prediction back needs no extra network.
The constant 1 lets the rule include steady effects, such as gravity.

B(z) depends on z because the same torque moves the arm differently in each pose. This is
called a bilinear Koopman model. For any given z, the rule is still linear in the torque u.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from kooparm.data import PracticeData

STATE_SIZE, TORQUE_SIZE = 4, 2


class KoopmanModel(nn.Module):
    def __init__(self, features: int = 16, hidden: int = 64, bilinear: bool = True):
        """
        features: how many extra quantities the network adds.
        bilinear: let the effect of a torque depend on the pose. If False, B is fixed.
        With features=0 and bilinear=False, this is a plain linear model.
        """
        super().__init__()
        self.sizes = {"features": features, "hidden": hidden, "bilinear": bilinear}
        self.size = STATE_SIZE + features + 1
        self.network = nn.Sequential(
            nn.Linear(STATE_SIZE, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, features),
        ) if features else None
        # Start from "nothing changes". The last row of z is always 1, so it is not learned.
        self.A_learned = nn.Parameter(torch.eye(self.size)[:-1])
        self.B_learned = nn.Parameter(torch.zeros(self.size - 1, TORQUE_SIZE))
        # How B changes with each entry of z.
        self.B_change = nn.Parameter(
            torch.zeros(self.size - 1, TORQUE_SIZE, self.size), requires_grad=bilinear
        )
        # Scaling, set from the training data, so that all numbers have a similar size.
        self.register_buffer("state_mean", torch.zeros(STATE_SIZE))
        self.register_buffer("state_scale", torch.ones(STATE_SIZE))
        self.register_buffer("torque_scale", torch.ones(TORQUE_SIZE))

    def set_scaling(self, data: PracticeData) -> None:
        states = torch.as_tensor(data.states, dtype=torch.float32).reshape(-1, STATE_SIZE)
        torques = torch.as_tensor(data.torques, dtype=torch.float32).reshape(-1, TORQUE_SIZE)
        self.state_mean.copy_(states.mean(0))
        self.state_scale.copy_(states.std(0))
        self.torque_scale.copy_(torques.std(0))

    def lift(self, scaled_state: torch.Tensor) -> torch.Tensor:
        """z: the scaled state, the extra quantities and the constant 1."""
        parts = [scaled_state]
        if self.network is not None:
            parts.append(self.network(scaled_state))
        parts.append(torch.ones_like(scaled_state[..., :1]))
        return torch.cat(parts, dim=-1)

    def advance(self, z: torch.Tensor, scaled_torque: torch.Tensor) -> torch.Tensor:
        """One time step of the rule, for a batch of z."""
        moved = z @ self.A_learned.T + scaled_torque @ self.B_learned.T
        if self.B_change.requires_grad:
            pairs = scaled_torque[:, :, None] * z[:, None, :]
            moved = moved + pairs.flatten(1) @ self.B_change.flatten(1).T
        return torch.cat([moved, torch.ones_like(z[..., :1])], dim=-1)

    # The methods below use NumPy arrays and real units (rad, rad/s, N m).

    @torch.no_grad()
    def encode(self, state) -> np.ndarray:
        """z for a real state."""
        state = torch.as_tensor(np.asarray(state), dtype=torch.float32)
        return self.lift((state - self.state_mean) / self.state_scale).double().numpy()

    @torch.no_grad()
    def rule(self) -> tuple[np.ndarray, np.ndarray]:
        """A and T, where B(z) = T @ z. B accepts torques in N m.

        A has shape (size, size) and T has shape (size, 2, size).
        """
        A = torch.cat([self.A_learned, torch.eye(self.size)[-1:]])
        T = self.B_change.clone()
        T[:, :, -1] += self.B_learned  # z ends in 1, so this adds the fixed part of B
        T = torch.cat([T, torch.zeros(1, TORQUE_SIZE, self.size)])
        return A.double().numpy(), (T / self.torque_scale[:, None]).double().numpy()

    def matrices(self, z) -> tuple[np.ndarray, np.ndarray]:
        """A and B(z) for one z."""
        A, T = self.rule()
        return A, T @ z

    def decode(self, z) -> np.ndarray:
        """The real state inside z."""
        return z[..., :STATE_SIZE] * self.state_scale.numpy() + self.state_mean.numpy()

    @torch.no_grad()
    def predict(self, states, torques) -> np.ndarray:
        """Predict many movements at once.

        states: starting states (n, 4). torques: (n, steps, 2). Returns (n, steps, 4).
        """
        torques = torch.as_tensor(np.asarray(torques), dtype=torch.float32) / self.torque_scale
        z = torch.as_tensor(self.encode(states), dtype=torch.float32)
        predictions = []
        for i in range(torques.shape[1]):
            z = self.advance(z, torques[:, i])
            predictions.append(self.decode(z.double().numpy()))
        return np.stack(predictions, axis=1)

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"sizes": self.sizes, "weights": self.state_dict()}, path)

    @classmethod
    def load(cls, path) -> "KoopmanModel":
        saved = torch.load(path, weights_only=True)
        model = cls(**saved["sizes"])
        model.load_state_dict(saved["weights"])
        return model.eval()


def train_koopman(
    data: PracticeData,
    features: int = 16,
    hidden: int = 64,
    bilinear: bool = True,
    horizon: int = 20,
    updates: int = 3000,
    batch_size: int = 128,
    learning_rate: float = 3e-3,
    seed: int = 0,
) -> KoopmanModel:
    """Train the model to predict `horizon` steps ahead, not only the next step.

    Small one-step errors build up, and the controller plans many steps ahead, so the
    model is trained on the same kind of long prediction that it will be used for.
    """
    steps = data.torques.shape[1]
    if steps < horizon:
        raise ValueError("each practice episode must be at least as long as the horizon")
    torch.manual_seed(seed)
    model = KoopmanModel(features, hidden, bilinear)
    model.set_scaling(data)
    states = (torch.as_tensor(data.states, dtype=torch.float32) - model.state_mean) / model.state_scale
    torques = torch.as_tensor(data.torques, dtype=torch.float32) / model.torque_scale

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates)
    offsets = torch.arange(horizon + 1)
    for _ in range(updates):
        # Pick random pieces of random episodes.
        episode = torch.randint(len(states), (batch_size, 1))
        start = torch.randint(steps - horizon + 1, (batch_size, 1))
        true_states = states[episode, start + offsets]
        used_torques = torques[episode, start + offsets[:-1]]

        true_z = model.lift(true_states)
        z, loss = true_z[:, 0], 0.0
        for i in range(horizon):
            z = model.advance(z, used_torques[:, i])
            state_error = (z[:, :STATE_SIZE] - true_states[:, i + 1]).square().mean()
            # The predicted extra quantities should also match the network's own.
            z_error = (z - true_z[:, i + 1]).square().mean()
            loss = loss + (state_error + 0.1 * z_error) / horizon
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
    return model.eval()
