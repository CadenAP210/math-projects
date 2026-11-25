"""Optimal transport between two images as one linear program.

Pixel i of the source holds mass aᵢ, pixel j of the target needs mass bⱼ (both sum to 1), and moving a unit
from i to j costs Cᵢⱼ = ‖pᵢ − qⱼ‖². The cheapest plan solves

    minimize Σᵢⱼ Cᵢⱼ Pᵢⱼ   s.t.   Σⱼ Pᵢⱼ = aᵢ,   Σᵢ Pᵢⱼ = bⱼ,   P ≥ 0,

and its square-rooted optimum is the Wasserstein-2 distance. The dual is
    maximize Σ aᵢ φᵢ + Σ bⱼ ψⱼ   s.t.   φᵢ + ψⱼ ≤ Cᵢⱼ,
so the certificate is a pair of potential images φ, ψ that never overpay for any route.

With m source and n target pixels there are m·n variables but only m + n − 1 independent rows (the two
sets of sums both add up to 1, so one row is dropped). The normal matrix A D Aᵀ has a closed form,

    [ diag(row sums of D)    D[:, :n−1]                   ]
    [ D[:, :n−1]ᵀ            diag(column sums of D[:, :n−1]) ]

with D reshaped to m × n, so the interior-point method never forms A at all.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import ipm
from .certify import certify_optimal


class TransportOperator:
    def __init__(self, m: int, n: int):
        self.m, self.n = m, n
        self.shape = (m + n - 1, m * n)

    def matvec(self, x):
        P = x.reshape(self.m, self.n)
        return np.concatenate([P.sum(axis=1), P.sum(axis=0)[: self.n - 1]])

    def rmatvec(self, y):
        phi, psi = y[: self.m], np.concatenate([y[self.m :], [0.0]])
        return (phi[:, None] + psi[None, :]).ravel()

    def normal(self, d):
        m, n = self.m, self.n
        D = d.reshape(m, n)
        M = np.zeros((m + n - 1, m + n - 1))
        M[np.arange(m), np.arange(m)] = D.sum(axis=1)
        M[:m, m:] = D[:, : n - 1]
        M[m:, :m] = D[:, : n - 1].T
        k = np.arange(m, m + n - 1)
        M[k, k] = D[:, : n - 1].sum(axis=0)
        return M

    def dense(self):
        A = np.zeros(self.shape)
        for i in range(self.m):
            A[i, i * self.n : (i + 1) * self.n] = 1
        for j in range(self.n - 1):
            A[self.m + j, j :: self.n] = 1
        return A


@dataclass
class TransportResult:
    plan: np.ndarray  # m × n
    phi: np.ndarray
    psi: np.ndarray
    cost: float
    iterations: int
    status: str
    certificate: object
    history: list


def support(img, threshold: float = 0.0):
    """Pixel coordinates (row, col) and normalized masses of the nonzero pixels of an image."""
    img = np.asarray(img, dtype=float)
    idx = np.argwhere(img > threshold)
    mass = img[img > threshold]
    return idx.astype(float), mass / mass.sum()


def solve_transport(a, b, C, tol: float = 1e-9) -> TransportResult:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    C = np.asarray(C, dtype=float)
    m, n = C.shape
    op = TransportOperator(m, n)
    rhs = np.concatenate([a, b[: n - 1]])
    r = ipm.solve(op, rhs, C.ravel(), tol=tol)
    phi = r.y[:m]
    psi = np.concatenate([r.y[m:], [0.0]])
    # Certify against the explicit matrix only when it is small enough to build.
    cert = None
    if m * n <= 40_000:
        cert = certify_optimal(op.dense(), rhs, C.ravel(), r.x, r.y, tol=1e-7)
    return TransportResult(r.x.reshape(m, n), phi, psi, r.objective, r.iterations, r.status, cert, r.history)


def certify_transport(a, b, C, P, phi, psi, tol: float = 1e-7) -> dict:
    """The optimality certificate written out for transport, without building the (m+n−1) × mn matrix."""
    scale = 1 + np.abs(C).max()
    marg = max(np.abs(P.sum(1) - a).max(), np.abs(P.sum(0) - b).max())
    viol = (phi[:, None] + psi[None, :] - C).max()
    pobj = (C * P).sum()
    dobj = a @ phi + b @ psi
    slack = C - phi[:, None] - psi[None, :]
    comp = np.abs(P * slack).max()
    checks = [
        {"name": "rows and columns add up", "value": float(marg), "ok": bool(marg < tol)},
        {"name": "P ≥ 0", "value": float(max(-P.min(), 0)), "ok": bool(P.min() > -tol)},
        {"name": "φᵢ + ψⱼ ≤ Cᵢⱼ", "value": float(max(viol, 0) / scale), "ok": bool(viol < tol * scale)},
        {"name": "primal cost = dual value", "value": float(abs(pobj - dobj) / (1 + abs(pobj))), "ok": bool(abs(pobj - dobj) < tol * (1 + abs(pobj)))},
        {"name": "mass only moves on tight routes", "value": float(comp / scale), "ok": bool(comp < tol * scale)},
    ]
    return {"valid": all(c["ok"] for c in checks), "checks": checks, "primal": float(pobj), "dual": float(dobj)}


def image_transport(src, dst, tol: float = 1e-9):
    """Transport between two grayscale images (same grid). Returns the result plus pixel coordinates."""
    p, a = support(src)
    q, b = support(dst)
    C = ((p[:, None, :] - q[None, :, :]) ** 2).sum(axis=2)
    res = solve_transport(a, b, C, tol=tol)
    return res, p, q, a, b, C
