"""The planned path: a point that moves around a circle at constant speed."""

from dataclasses import dataclass

import numpy as np

from kooparm.arm import ArmParams, tip_jacobian


@dataclass(frozen=True)
class Reference:
    """Where the arm should be at one moment."""

    t: float  # the moment (s)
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
        jacobian = tip_jacobian(self.params, q)
        dq = np.linalg.solve(jacobian, velocity)
        ddq = np.linalg.solve(jacobian, acceleration - self._turning_acceleration(q, dq))
        return Reference(t, tip, q, dq, ddq)

    def inverse_kinematics(self, tip) -> np.ndarray:
        """Joint angles that put the tip at this point, with the elbow bent downwards."""
        l1, l2 = self.params.l1, self.params.l2
        x, y = tip
        cos_q2 = (x**2 + y**2 - l1**2 - l2**2) / (2 * l1 * l2)
        q2 = np.arccos(cos_q2)
        q1 = np.arctan2(y, x) - np.arctan2(l2 * np.sin(q2), l1 + l2 * cos_q2)
        return np.array([q1, q2])

    def _turning_acceleration(self, q, dq) -> np.ndarray:
        """Tip acceleration caused by the joints turning, even at constant joint speed."""
        a1, a12 = q[0], q[0] + q[1]
        w1, w12 = dq[0], dq[0] + dq[1]
        link1 = self.params.l1 * w1**2 * np.array([np.cos(a1), np.sin(a1)])
        link2 = self.params.l2 * w12**2 * np.array([np.cos(a12), np.sin(a12)])
        return -(link1 + link2)
