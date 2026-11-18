"""Step 1: time integrators on a spring-mass system, x'' = -(k/m) x.

Explicit Euler updates position with the old velocity and gains energy every step.
Semi-implicit (symplectic) Euler updates velocity first, then position with the new
velocity: it preserves a shadow energy, so the error oscillates instead of drifting.
Velocity Verlet is the symmetric, second-order version of the same idea.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

METHODS = ("explicit", "symplectic", "verlet")


@dataclass(frozen=True)
class SpringMass:
    mass: float
    stiffness: float

    @property
    def omega(self) -> float:
        return float(np.sqrt(self.stiffness / self.mass))

    def acceleration(self, x):
        return -self.stiffness / self.mass * x

    def energy(self, x, v):
        x, v = np.asarray(x, dtype=float), np.asarray(v, dtype=float)
        return 0.5 * self.mass * v**2 + 0.5 * self.stiffness * x**2

    def exact(self, x0: float, v0: float, t):
        w = self.omega
        t = np.asarray(t, dtype=float)
        x = x0 * np.cos(w * t) + v0 / w * np.sin(w * t)
        v = -x0 * w * np.sin(w * t) + v0 * np.cos(w * t)
        return x, v


def step(system: SpringMass, method: str, x: float, v: float, dt: float) -> tuple[float, float]:
    a = system.acceleration
    if method == "explicit":
        return x + dt * v, v + dt * a(x)
    if method == "symplectic":
        v = v + dt * a(x)
        return x + dt * v, v
    if method == "verlet":
        v_half = v + 0.5 * dt * a(x)
        x = x + dt * v_half
        return x, v_half + 0.5 * dt * a(x)
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


def simulate(system: SpringMass, method: str, x0: float, v0: float, dt: float, steps: int):
    """Returns (t, x, v), each of length steps + 1, starting from the initial state."""
    x = np.empty(steps + 1)
    v = np.empty(steps + 1)
    x[0], v[0] = x0, v0
    for i in range(steps):
        x[i + 1], v[i + 1] = step(system, method, x[i], v[i], dt)
    return dt * np.arange(steps + 1), x, v


def energy_drift(system: SpringMass, x0: float, v0: float, dt: float, periods: float) -> dict:
    """Relative energy error of each method over a number of oscillation periods."""
    steps = int(round(periods * 2 * np.pi / system.omega / dt))
    e0 = float(system.energy(x0, v0))
    out = {}
    for method in METHODS:
        t, x, v = simulate(system, method, x0, v0, dt, steps)
        rel = (system.energy(x, v) - e0) / e0
        out[method] = {
            "t": t,
            "relative": rel,
            "final_relative": float(rel[-1]),
            "max_relative": float(np.abs(rel).max()),
        }
    return out
