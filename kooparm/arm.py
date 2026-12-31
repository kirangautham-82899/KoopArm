"""Physics of a two-link robot arm moving in a vertical plane.

The arm is like a human arm: link 1 is the upper arm, link 2 is the forearm,
and there is a motor at the shoulder and another at the elbow.

Angles
    q1: angle of link 1 from the horizontal x-axis (anticlockwise is positive)
    q2: angle of link 2 relative to link 1
    The arm hangs straight down at q1 = -pi/2, q2 = 0.

State
    [q1, q2, dq1, dq2], in rad and rad/s

Equation of motion
    M(q) ddq + C(q, dq) dq + g(q) + friction * dq = torque + J(q)^T push
    where push is an outside force on the arm tip.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ArmParams:
    """Physical properties of the arm. Each link is a uniform rod."""

    l1: float = 0.5  # length of link 1 (m)
    l2: float = 0.5  # length of link 2 (m)
    m1: float = 1.0  # mass of link 1 (kg)
    m2: float = 1.0  # mass of link 2 (kg)
    friction: float = 0.1  # viscous friction at each joint (N m s/rad)
    gravity: float = 9.81  # (m/s^2)
    max_torque: tuple[float, float] = (20.0, 10.0)  # shoulder, elbow (N m)


def tip_jacobian(params: ArmParams, q) -> np.ndarray:
    """J(q): turns joint speeds into tip speed. Its transpose turns a tip force into torques."""
    s1, c1 = np.sin(q[0]), np.cos(q[0])
    s12, c12 = np.sin(q[0] + q[1]), np.cos(q[0] + q[1])
    l1, l2 = params.l1, params.l2
    return np.array([[-l1 * s1 - l2 * s12, -l2 * s12], [l1 * c1 + l2 * c12, l2 * c12]])


def nearest_turn(q, target) -> np.ndarray:
    """The same pose as q, written with the angles closest to the target.

    After a violent push the arm can spin a full turn. It is then in the same place, but its
    angles differ by 2 pi. Without this, a controller would unwind the turn instead of
    taking the short way back.
    """
    return target + (q - target + np.pi) % (2 * np.pi) - np.pi


class TwoLinkArm:
    """Simulates the arm. Call `reset` once, then `step` repeatedly."""

    def __init__(self, params: ArmParams | None = None, dt: float = 0.02, substeps: int = 10):
        """
        dt: time between controller decisions (s). 0.02 s is 50 per second.
        substeps: smaller physics steps inside each dt, for accuracy.
        """
        if dt <= 0 or substeps < 1:
            raise ValueError("dt must be positive and substeps must be at least 1")
        self.params = params or ArmParams()
        self.dt = dt
        self.substeps = substeps
        self.max_torque = np.array(self.params.max_torque, dtype=float)
        self.reset()

    def reset(self, q=(-np.pi / 2, 0.0), dq=(0.0, 0.0)) -> np.ndarray:
        """Place the arm at angles q and speeds dq. The default is hanging at rest."""
        self.state = np.array([*q, *dq], dtype=float)
        if self.state.shape != (4,):
            raise ValueError("q and dq must each contain two values")
        return self.state.copy()

    def step(self, torque, push=(0.0, 0.0)) -> np.ndarray:
        """Apply motor torques for one time step and return the new state.

        push: outside force (x, y) on the arm tip (N). Motor limits do not apply to it.
        """
        torque = self.clip_torque(torque)
        push = np.asarray(push, dtype=float)
        if push.shape != (2,):
            raise ValueError("push must contain two values: x and y force")
        h = self.dt / self.substeps
        x = self.state
        for _ in range(self.substeps):
            # Fourth-order Runge-Kutta: average four slope estimates per substep.
            k1 = self.derivative(x, torque, push)
            k2 = self.derivative(x + h / 2 * k1, torque, push)
            k3 = self.derivative(x + h / 2 * k2, torque, push)
            k4 = self.derivative(x + h * k3, torque, push)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.state = x
        return x.copy()

    def clip_torque(self, torque) -> np.ndarray:
        """Limit the torques to what the motors can produce."""
        torque = np.asarray(torque, dtype=float)
        if torque.shape != (2,):
            raise ValueError("torque must contain two values: shoulder and elbow")
        return np.clip(torque, -self.max_torque, self.max_torque)

    def derivative(self, state, torque, push=(0.0, 0.0)) -> np.ndarray:
        """Rate of change of the state: joint speeds, then joint accelerations."""
        q, dq = state[:2], state[2:]
        force = torque + tip_jacobian(self.params, q).T @ push
        force = force - self.coriolis(q, dq) - self.gravity_torque(q) - self.params.friction * dq
        ddq = np.linalg.solve(self.mass_matrix(q), force)
        return np.concatenate([dq, ddq])

    def mass_matrix(self, q) -> np.ndarray:
        """M(q): how hard the joints are to accelerate in this pose."""
        p = self.params
        c2 = np.cos(q[1])
        # A uniform rod has its centre halfway along, and inertia m l^2 / 3 about its end.
        m22 = p.m2 * p.l2**2 / 3
        coupling = p.m2 * p.l1 * p.l2 / 2 * c2
        m12 = m22 + coupling
        m11 = p.m1 * p.l1**2 / 3 + p.m2 * p.l1**2 + m22 + 2 * coupling
        return np.array([[m11, m12], [m12, m22]])

    def coriolis(self, q, dq) -> np.ndarray:
        """C(q, dq) dq: how the moving links pull on each other."""
        p = self.params
        h = p.m2 * p.l1 * p.l2 / 2 * np.sin(q[1])
        return np.array([-h * (2 * dq[0] * dq[1] + dq[1] ** 2), h * dq[0] ** 2])

    def gravity_torque(self, q) -> np.ndarray:
        """g(q): the torque needed to hold the arm still against gravity."""
        p = self.params
        elbow = p.m2 * p.gravity * p.l2 / 2 * np.cos(q[0] + q[1])
        shoulder = (p.m1 / 2 + p.m2) * p.gravity * p.l1 * np.cos(q[0]) + elbow
        return np.array([shoulder, elbow])

    def joint_positions(self, q=None) -> tuple[np.ndarray, np.ndarray]:
        """(x, y) positions of the elbow and the arm tip, with the shoulder at (0, 0)."""
        p = self.params
        q = self.state[:2] if q is None else q
        elbow = p.l1 * np.array([np.cos(q[0]), np.sin(q[0])])
        tip = elbow + p.l2 * np.array([np.cos(q[0] + q[1]), np.sin(q[0] + q[1])])
        return elbow, tip

    def energy(self, state=None) -> float:
        """Total energy: kinetic plus potential (J)."""
        p = self.params
        state = self.state if state is None else state
        q, dq = state[:2], state[2:]
        elbow, tip = self.joint_positions(q)
        kinetic = 0.5 * dq @ self.mass_matrix(q) @ dq
        potential = p.gravity * (p.m1 * elbow[1] / 2 + p.m2 * (elbow[1] + tip[1]) / 2)
        return float(kinetic + potential)
