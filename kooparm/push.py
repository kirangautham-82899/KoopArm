"""The sudden push that knocks the arm off its path."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Push:
    """A constant force on the arm tip for a short time."""

    start: float  # when it begins (s)
    duration: float  # how long it lasts (s)
    force: tuple[float, float]  # (x, y) force (N)

    def __post_init__(self):
        if self.start < 0 or self.duration <= 0:
            raise ValueError("start must not be negative and duration must be positive")

    def at(self, t: float) -> np.ndarray:
        """The force at time t: zero before and after the push."""
        # The tiny margin stops rounding errors from adding or losing a time step.
        active = self.start - 1e-9 <= t < self.start + self.duration - 1e-9
        return np.array(self.force if active else (0.0, 0.0), dtype=float)


NORMAL, STRONG = (5.0, 15.0), (15.0, 40.0)  # ranges of push strength (N)


def random_push(
    rng: np.random.Generator,
    strength: tuple[float, float] = NORMAL,
    start: tuple[float, float] = (1.0, 5.0),
    duration: float = 0.1,
) -> Push:
    """A push with random strength (N), start time (s) and direction.

    The same rng seed always gives the same pushes, so every controller can be
    tested on exactly the same ones.
    """
    size = rng.uniform(*strength)
    angle = rng.uniform(0, 2 * np.pi)
    force = (float(size * np.cos(angle)), float(size * np.sin(angle)))
    return Push(start=float(rng.uniform(*start)), duration=duration, force=force)
