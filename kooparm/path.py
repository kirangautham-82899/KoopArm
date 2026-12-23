"""The planned path: a point that moves around a circle at constant speed."""

from dataclasses import dataclass

import numpy as np

from kooparm.arm import ArmParams


@dataclass(frozen=True)
class Reference:
    """Where the arm should be at one moment."""

    tip: np.ndarray  # tip position (m)
    q: np.ndarray  # joint angles (rad)
    dq: np.ndarray  # joint speeds (rad/s)
    ddq: np.ndarray  # joint accelerations (rad/s^2)


class CirclePath:
    """A circle for the arm tip to follow, anticlockwise from its rightmost point."""

    def __init__(
        self,
        params: ArmParams | None = None,
        center: tuple[float, float] = (0.5, -0.3),
        radius: float = 0.2,
        period: float = 4.0,
    ):
        """
        center, radius: the circle (m), with the shoulder at (0, 0).
        period: time for one full circle (s).
        """
        self.params = params or ArmParams()
        self.center = np.array(center, dtype=float)
        self.radius = radius
        self.period = period
        if radius <= 0 or period <= 0:
            raise ValueError("radius and period must be positive")

        # The tip can only reach points between these two distances from the shoulder.
        # At exactly either limit the arm is straight or folded, and cannot be controlled.
        distance = np.linalg.norm(self.center)
        nearest, farthest = abs(distance - radius), distance + radius
        inner, outer = abs(self.params.l1 - self.params.l2), self.params.l1 + self.params.l2
        # If the shoulder is inside the circle, the joint angles would have to wrap around.
        if distance <= radius or nearest <= inner or farthest >= outer:
            raise ValueError("the arm cannot follow this circle: move it or make it smaller")

    def at(self, t: float) -> Reference:
        """Where the arm should be at time t (s)."""
        w = 2 * np.pi / self.period
        direction = np.array([np.cos(w * t), np.sin(w * t)])
        tip = self.center + self.radius * direction
        velocity = self.radius * w * np.array([-direction[1], direction[0]])
        acceleration = -self.radius * w**2 * direction

        q = self.inverse_kinematics(tip)
        jacobian, bend = self._jacobian(q)
        dq = np.linalg.solve(jacobian, velocity)
        ddq = np.linalg.solve(jacobian, acceleration - bend(dq))
        return Reference(tip, q, dq, ddq)

    def inverse_kinematics(self, tip) -> np.ndarray:
        """Joint angles that put the tip at this point, with the elbow bent downwards."""
        l1, l2 = self.params.l1, self.params.l2
        x, y = tip
        cos_q2 = (x**2 + y**2 - l1**2 - l2**2) / (2 * l1 * l2)
        q2 = np.arccos(cos_q2)
        q1 = np.arctan2(y, x) - np.arctan2(l2 * np.sin(q2), l1 + l2 * cos_q2)
        return np.array([q1, q2])

    def _jacobian(self, q):
        """How joint speeds turn into tip speed, and the extra tip acceleration from turning."""
        l1, l2 = self.params.l1, self.params.l2
        s1, c1 = np.sin(q[0]), np.cos(q[0])
        s12, c12 = np.sin(q[0] + q[1]), np.cos(q[0] + q[1])
        jacobian = np.array([[-l1 * s1 - l2 * s12, -l2 * s12], [l1 * c1 + l2 * c12, l2 * c12]])

        def bend(dq):
            w1, w12 = dq[0], dq[0] + dq[1]
            return -np.array(
                [l1 * c1 * w1**2 + l2 * c12 * w12**2, l1 * s1 * w1**2 + l2 * s12 * w12**2]
            )

        return jacobian, bend
