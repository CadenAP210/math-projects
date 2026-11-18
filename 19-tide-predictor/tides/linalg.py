"""Least squares by Householder QR.

Solving the normal equations AᵀA x = Aᵀb squares the condition number of A.
QR works on A directly: reflect A into upper-triangular R, apply the same
reflections to b, and back-substitute R x = Qᵀb.
"""

from __future__ import annotations

import numpy as np


def _reflect(a: np.ndarray) -> tuple[list[np.ndarray | None], np.ndarray]:
    """Householder-reduce a copy of ``a``. Returns the unit reflector vectors and R (m×n)."""
    r = np.array(a, dtype=np.float64)
    m, n = r.shape
    if m < n:
        raise ValueError("least squares needs at least as many rows as columns")
    reflectors: list[np.ndarray | None] = []
    for j in range(n):
        x = r[j:, j]
        norm = np.linalg.norm(x)
        if norm == 0.0:
            reflectors.append(None)
            continue
        # Reflect x onto −sign(x₀)‖x‖e₁: adding with matching sign avoids cancellation.
        v = x.copy()
        v[0] += np.copysign(norm, x[0])
        v /= np.linalg.norm(v)
        r[j:, j:] -= 2.0 * np.outer(v, v @ r[j:, j:])
        reflectors.append(v)
    return reflectors, r


def householder_qr(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reduced QR: Q is m×n with orthonormal columns, R is n×n upper triangular."""
    reflectors, r = _reflect(a)
    m, n = r.shape
    q = np.eye(m, n)
    for j in reversed(range(n)):
        v = reflectors[j]
        if v is not None:
            q[j:, :] -= 2.0 * np.outer(v, v @ q[j:, :])
    return q, np.triu(r[:n])


def solve_least_squares(a: np.ndarray, b: np.ndarray, rtol: float = 1e-10) -> np.ndarray:
    """Minimize ‖Ax − b‖₂. Raises LinAlgError if A's columns are (numerically) dependent."""
    reflectors, r = _reflect(a)
    n = r.shape[1]
    y = np.array(b, dtype=np.float64)
    for j, v in enumerate(reflectors):
        if v is not None:
            y[j:] -= 2.0 * v * (v @ y[j:])

    diag = np.abs(np.diag(r[:n]))
    if diag.min() <= rtol * diag.max():
        raise np.linalg.LinAlgError(
            "columns are nearly dependent; the record is too short to separate these frequencies"
        )
    x = np.zeros(n)
    for i in reversed(range(n)):
        x[i] = (y[i] - r[i, i + 1 : n] @ x[i + 1 :]) / r[i, i]
    return x
