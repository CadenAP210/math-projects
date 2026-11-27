"""AR(p) fitting two ways: Yule–Walker (method of moments) and conditional least squares.

For a long stationary series the two agree to O(1/n): they solve nearly the same normal equations, the
difference being whether the lag products are summed over the overlapping stretch only (least squares) or
over the whole series with the mean removed once and division by n (Yule–Walker).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import acf as A


@dataclass
class ARFit:
    phi: np.ndarray
    mean: float
    sigma2: float
    method: str

    def aic(self, n: int) -> float:
        return n * np.log(self.sigma2) + 2 * (len(self.phi) + 1)


def yule_walker(x: np.ndarray, p: int) -> ARFit:
    x = np.asarray(x, float)
    phi, _, v = A.durbin_levinson(A.acovf(x, p), p)
    return ARFit(phi, float(x.mean()), float(v[p]), "yule-walker")


def lagmatrix(x: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows t = p..n−1 of [x_{t−1}, …, x_{t−p}] and the matching x_t."""
    n = len(x)
    X = np.column_stack([x[p - k : n - k] for k in range(1, p + 1)])
    return X, x[p:]


def least_squares(x: np.ndarray, p: int) -> ARFit:
    """Regress x_t on a constant and its p lags. The mean is c / (1 − Σφ)."""
    x = np.asarray(x, float)
    X, y = lagmatrix(x, p)
    X1 = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    e = y - X1 @ beta
    phi = beta[1:]
    mean = beta[0] / (1 - phi.sum())
    return ARFit(phi, float(mean), float(e @ e / len(y)), "least squares")


def choose_order(x: np.ndarray, pmax: int) -> tuple[int, np.ndarray]:
    """AIC of Yule–Walker fits for p = 0..pmax, from one Durbin–Levinson pass."""
    n = len(x)
    _, _, v = A.durbin_levinson(A.acovf(x, pmax), pmax)
    aic = n * np.log(v) + 2 * (np.arange(pmax + 1) + 1)
    return int(np.argmin(aic)), aic


def is_stationary(phi: np.ndarray) -> bool:
    """All roots of 1 − φ1 z − … − φp z^p outside the unit circle."""
    if len(phi) == 0:
        return True
    roots = np.roots(np.r_[-phi[::-1], 1.0])
    return bool(np.all(np.abs(roots) > 1))


def forecast(fit: ARFit, x: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Point forecasts and their standard errors, from the ψ-weights of the AR polynomial."""
    p = len(fit.phi)
    hist = list(np.asarray(x[-p:], float) - fit.mean) if p else []
    out = []
    for _ in range(h):
        nxt = float(np.dot(fit.phi, hist[::-1][:p])) if p else 0.0
        out.append(nxt)
        hist.append(nxt)
    psi = psi_weights(fit.phi, np.zeros(0), h)
    se = np.sqrt(fit.sigma2 * np.cumsum(psi**2))
    return np.array(out) + fit.mean, se


def psi_weights(phi: np.ndarray, theta: np.ndarray, n: int) -> np.ndarray:
    """ψ_0..ψ_{n−1} of θ(B)/φ(B) with φ(B) = 1 − Σφ_i B^i and θ(B) = 1 + Σθ_j B^j."""
    psi = np.zeros(n)
    for j in range(n):
        v = 1.0 if j == 0 else (theta[j - 1] if j - 1 < len(theta) else 0.0)
        for i in range(1, min(j, len(phi)) + 1):
            v += phi[i - 1] * psi[j - i]
        psi[j] = v
    return psi
