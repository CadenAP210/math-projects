"""The mean–variance frontier in closed form, by Lagrange multipliers.

    minimize ½ wᵀΣw   subject to   μᵀw = r,   1ᵀw = 1.

Stationarity of L = ½wᵀΣw − λ(μᵀw − r) − γ(1ᵀw − 1) gives Σw = λμ + γ1, so w = λΣ⁻¹μ + γΣ⁻¹1. Putting that
into the two constraints, with

    A = 1ᵀΣ⁻¹1,   B = 1ᵀΣ⁻¹μ,   C = μᵀΣ⁻¹μ,   D = AC − B²  (> 0 unless μ is a multiple of 1),

gives λ = (Ar − B)/D and γ = (C − Br)/D, and the frontier variance is a parabola in r:

    σ²(r) = wᵀΣw = λr + γ = (A r² − 2B r + C)/D.

Its vertex is the global minimum-variance portfolio Σ⁻¹1/A (return B/A, variance 1/A). With a risk-free
rate the best Sharpe ratio is reached by the tangency portfolio Σ⁻¹(μ − r_f 1)/(1ᵀΣ⁻¹(μ − r_f 1)), and the
square of that maximal Sharpe ratio is (μ − r_f 1)ᵀΣ⁻¹(μ − r_f 1).

λ is the shadow price of the return target: dσ²/dr = 2λ, so it says how much variance one more unit of
return costs. Short sales are allowed here; the long-only frontier needs the QP in qp.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Frontier:
    A: float
    B: float
    C: float
    D: float
    w_ones: np.ndarray  # Σ⁻¹1
    w_mu: np.ndarray  # Σ⁻¹μ

    def multipliers(self, r: float) -> tuple[float, float]:
        return (self.A * r - self.B) / self.D, (self.C - self.B * r) / self.D

    def weights(self, r: float) -> np.ndarray:
        lam, gam = self.multipliers(r)
        return lam * self.w_mu + gam * self.w_ones

    def variance(self, r):
        r = np.asarray(r, float)
        return (self.A * r**2 - 2 * self.B * r + self.C) / self.D

    @property
    def gmv(self) -> np.ndarray:
        return self.w_ones / self.A

    @property
    def gmv_return(self) -> float:
        return self.B / self.A

    def tangency(self, rf: float = 0.0) -> np.ndarray:
        x = self.w_mu - rf * self.w_ones
        return x / x.sum()

    def max_sharpe(self, rf: float = 0.0) -> float:
        # (μ − rf1)ᵀΣ⁻¹(μ − rf1) = C − 2 rf B + rf² A
        return float(np.sqrt(self.C - 2 * rf * self.B + rf**2 * self.A))


def frontier(Sigma, mu) -> Frontier:
    Sigma = np.asarray(Sigma, float)
    mu = np.asarray(mu, float)
    L = np.linalg.cholesky(Sigma)

    def solve(b):
        return np.linalg.solve(L.T, np.linalg.solve(L, b))

    ones = np.ones(len(mu))
    w1, wm = solve(ones), solve(mu)
    A, B, C = ones @ w1, ones @ wm, mu @ wm
    return Frontier(float(A), float(B), float(C), float(A * C - B * B), w1, wm)


def gmv(Sigma) -> np.ndarray:
    w = np.linalg.solve(np.asarray(Sigma, float), np.ones(len(Sigma)))
    return w / w.sum()


def risk_contributions(w, Sigma) -> np.ndarray:
    """Share of portfolio variance from each asset: w_i (Σw)_i / wᵀΣw (they sum to 1)."""
    w = np.asarray(w, float)
    m = Sigma @ w
    return w * m / (w @ m)
