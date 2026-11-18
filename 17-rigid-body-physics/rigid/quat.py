"""Unit quaternions as numpy arrays (w, x, y, z). A body's orientation q maps body to world: v' = q v q*."""

from __future__ import annotations

import numpy as np

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def multiply(a, b) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def conjugate(q) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def normalize(q) -> np.ndarray:
    return np.asarray(q, dtype=float) / np.linalg.norm(q)


def from_axis_angle(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])


def rotate(q, v) -> np.ndarray:
    """q v q*, expanded: v + 2w (u x v) + 2 u x (u x v) with u the vector part."""
    w, u = q[0], np.asarray(q[1:])
    v = np.asarray(v, dtype=float)
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def to_matrix(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def integrate(q, omega, dt: float) -> np.ndarray:
    """dq/dt = 1/2 (0, omega) q for a world-frame angular velocity, then back onto the unit sphere."""
    dq = 0.5 * dt * multiply(np.concatenate([[0.0], omega]), q)
    return normalize(q + dq)
