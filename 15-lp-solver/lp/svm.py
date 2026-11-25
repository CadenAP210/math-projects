"""A support vector machine trained by the interior-point method extended to quadratic programs.

The soft-margin SVM's dual problem is a QP:

    minimize  ½ αᵀQα − 1ᵀα   s.t.   yᵀα = 0,   0 ≤ α ≤ C,      Qᵢⱼ = yᵢ yⱼ K(xᵢ, xⱼ).

The classifier is f(x) = Σⱼ αⱼ yⱼ K(xⱼ, x) + β. Points with αᵢ > 0 are the support vectors; those with
0 < αᵢ < C sit exactly on the margin, yᵢ f(xᵢ) = 1.

The bias β falls out of the solver: with λ the multiplier of yᵀα = 0, stationarity for a margin point reads
yᵢ(f(xᵢ) − β) − 1 − λyᵢ = 0, and yᵢ f(xᵢ) = 1 turns that into β = −λ. So the offset is the price of the
balance constraint, no averaging over support vectors needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import ipm


def kernel(X, Z, kind: str = "rbf", gamma: float = 1.0, degree: int = 3, coef0: float = 1.0):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    Z = np.atleast_2d(np.asarray(Z, dtype=float))
    if kind == "linear":
        return X @ Z.T
    if kind == "rbf":
        d2 = (X * X).sum(1)[:, None] + (Z * Z).sum(1)[None, :] - 2 * X @ Z.T
        return np.exp(-gamma * np.maximum(d2, 0))
    if kind == "poly":
        return (gamma * X @ Z.T + coef0) ** degree
    raise ValueError(f"unknown kernel {kind!r}")


@dataclass
class SVM:
    X: np.ndarray
    y: np.ndarray
    alpha: np.ndarray
    bias: float
    kind: str
    gamma: float
    C: float
    iterations: int
    status: str
    dual_objective: float
    history: list

    def decision(self, Z):
        sv = self.alpha > 1e-8 * self.C
        return kernel(Z, self.X[sv], self.kind, self.gamma) @ (self.alpha[sv] * self.y[sv]) + self.bias

    def predict(self, Z):
        return np.where(self.decision(Z) >= 0, 1, -1)

    @property
    def support(self):
        return np.flatnonzero(self.alpha > 1e-6 * self.C)

    @property
    def on_margin(self):
        return np.flatnonzero((self.alpha > 1e-6 * self.C) & (self.alpha < (1 - 1e-6) * self.C))

    @property
    def weights(self):
        """w = Σ αᵢ yᵢ xᵢ, for the linear kernel."""
        return (self.alpha * self.y) @ self.X


def train(X, y, C: float = 1.0, kind: str = "rbf", gamma: float = 1.0, tol: float = 1e-9) -> SVM:
    X = np.asarray(X, dtype=float)
    y = np.where(np.asarray(y) > 0, 1.0, -1.0)
    n = len(y)
    K = kernel(X, X, kind, gamma)
    Q = (y[:, None] * y[None, :]) * K
    r = ipm.solve(y[None, :], np.zeros(1), -np.ones(n), Q=Q, u=np.full(n, float(C)), tol=tol, scale=False)
    alpha = np.clip(r.x, 0, C)
    return SVM(X, y, alpha, float(-r.y[0]), kind, gamma, C, r.iterations, r.status, float(-r.objective), r.history)
