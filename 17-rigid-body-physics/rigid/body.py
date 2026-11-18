"""Step 2: a rigid body under the Newton-Euler equations, m a = F and I alpha + omega x (I omega) = tau."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rigid import quat


@dataclass(frozen=True)
class Sphere:
    radius: float

    def inertia(self, mass: float) -> np.ndarray:
        return np.eye(3) * (0.4 * mass * self.radius**2)


@dataclass(frozen=True)
class Box:
    half: tuple[float, float, float]  # half extents along the body's x, y, z

    def inertia(self, mass: float) -> np.ndarray:
        x, y, z = (2 * h for h in self.half)
        return np.diag([y * y + z * z, x * x + z * z, x * x + y * y]) * (mass / 12.0)


def skew(v) -> np.ndarray:
    """The matrix of v x (.)."""
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


import itertools

_SERIAL = itertools.count()


class Body:
    """mass 0 makes the body static: infinite mass and inertia, never integrated."""

    def __init__(self, shape, mass: float, position=(0, 0, 0), orientation=quat.IDENTITY,
                 velocity=(0, 0, 0), angular_velocity=(0, 0, 0), friction: float = 0.5,
                 restitution: float = 0.0, name: str = ""):
        self.shape = shape
        self.mass = float(mass)
        self.inv_mass = 1.0 / mass if mass > 0 else 0.0
        self.inertia_body = shape.inertia(mass) if mass > 0 else np.zeros((3, 3))
        self.inv_inertia_body = np.linalg.inv(self.inertia_body) if mass > 0 else np.zeros((3, 3))
        self.position = np.array(position, dtype=float)
        self.orientation = quat.normalize(orientation)
        self.velocity = np.array(velocity, dtype=float)
        self.angular_velocity = np.array(angular_velocity, dtype=float)  # world frame
        self.friction = friction
        self.restitution = restitution
        self.name = name
        self.serial = next(_SERIAL)  # creation order: a stable, symmetric tie-break for collision

    @property
    def static(self) -> bool:
        return self.inv_mass == 0.0

    @property
    def orientation(self) -> np.ndarray:
        return self._orientation

    @orientation.setter
    def orientation(self, q) -> None:
        self._orientation = quat.normalize(q)
        self._rotation = None  # derived matrices are rebuilt on demand
        self._inv_inertia_world = None

    def rotation(self) -> np.ndarray:
        if self._rotation is None:
            self._rotation = quat.to_matrix(self._orientation)
        return self._rotation

    def inertia_world(self) -> np.ndarray:
        r = self.rotation()
        return r @ self.inertia_body @ r.T

    def inv_inertia_world(self) -> np.ndarray:
        if self._inv_inertia_world is None:
            r = self.rotation()
            self._inv_inertia_world = r @ self.inv_inertia_body @ r.T
        return self._inv_inertia_world

    def angular_velocity_body(self) -> np.ndarray:
        return self.rotation().T @ self.angular_velocity

    def angular_momentum(self) -> np.ndarray:
        return self.inertia_world() @ self.angular_velocity

    def kinetic_energy(self) -> float:
        w = self.angular_velocity
        return 0.5 * self.mass * self.velocity @ self.velocity + 0.5 * w @ self.inertia_world() @ w

    def velocity_at(self, point) -> np.ndarray:
        return self.velocity + np.cross(self.angular_velocity, np.asarray(point) - self.position)

    GYRO_ITERATIONS = 3
    GYRO_METHODS = ("midpoint", "backward", "explicit")
    gyro = "midpoint"

    def integrate_velocity(self, dt: float, gravity) -> None:
        """Gravity, then the gyroscopic term -w x (I w) in the body frame, where I is constant.

        - midpoint (default): f(w) = I (w - w0) + dt m x (I m) = 0 with m = (w + w0)/2, solved by
          Newton with Jacobian J = I + dt/2 (skew(m) I - skew(I m)). The midpoint rule conserves
          every quadratic invariant, so kinetic energy and |I w| are kept exactly.
        - backward: one Newton step on I (w - w0) + dt w x (I w) = 0, J = I + dt (skew(w0) I -
          skew(I w0)) (Catto's choice for games): stable, but it bleeds energy.
        - explicit: w = w0 - dt I^-1 (w0 x I w0), which gains energy every step.
        """
        if self.static:
            return
        self.velocity = self.velocity + dt * np.asarray(gravity)
        r = self.rotation()
        w0 = r.T @ self.angular_velocity
        inertia = self.inertia_body
        if self.gyro == "explicit":
            w = w0 - dt * self.inv_inertia_body @ np.cross(w0, inertia @ w0)
        elif self.gyro == "backward":
            f = dt * np.cross(w0, inertia @ w0)
            jac = inertia + dt * (skew(w0) @ inertia - skew(inertia @ w0))
            w = w0 - np.linalg.solve(jac, f)
        else:
            w = w0.copy()
            for _ in range(self.GYRO_ITERATIONS):
                m = 0.5 * (w + w0)
                f = inertia @ (w - w0) + dt * np.cross(m, inertia @ m)
                jac = inertia + 0.5 * dt * (skew(m) @ inertia - skew(inertia @ m))
                w = w - np.linalg.solve(jac, f)
        self.angular_velocity = r @ w

    def integrate_position(self, dt: float) -> None:
        if self.static:
            return
        self.position = self.position + dt * self.velocity
        self.orientation = quat.integrate(self.orientation, self.angular_velocity, dt)
