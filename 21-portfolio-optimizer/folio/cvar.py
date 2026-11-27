"""Minimum-CVaR portfolios as a linear program (Rockafellar and Uryasev, 2000).

With scenarios r_1 .. r_S of asset returns (here, the last S days), the loss of portfolio w in scenario s is
−r_sᵀw, and CVaR at level α is min over v of v + 1/((1 − α)S) Σ_s (−r_sᵀw − v)⁺. Replacing each (·)⁺ by a new
variable u_s ≥ 0 with u_s ≥ −r_sᵀw − v makes the whole problem linear:

    minimize   v + 1/((1 − α)S) Σ u_s
    subject to u_s + r_sᵀw + v ≥ 0,   u ≥ 0,   1ᵀw = 1,   w ≥ 0   (and optionally μᵀw ≥ target).

At the optimum, v is the portfolio's VaR and the objective its CVaR. The solver is project 15's interior-point
method, so this file only builds the standard form  min cᵀx, Ax = b, x ≥ 0  with x = (w, v', u, slacks).

Two details matter to the interior-point method. v is free, and splitting it as v⁺ − v⁻ leaves a direction
(both growing) along which nothing changes, which makes it stall. A long-only portfolio's VaR can't be below
the smallest single-asset loss in any scenario, ℓ = min_{s,i} (−r_si), so v = ℓ + v' with v' ≥ 0 instead.
And daily returns are of order 0.01, so the scenarios are scaled to percent first; the weights don't change
and CVaR scales back exactly.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _lp():
    try:
        from lp import ipm  # in the browser the files are copied next to folio/
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "15-lp-solver"))
        from lp import ipm
    return ipm


@dataclass
class CVaRResult:
    w: np.ndarray
    var: float
    cvar: float
    status: str
    iterations: int
    residual: float = 0.0  # max |Ax − b| relative to 1 + max |b|


def standard_form(scen: np.ndarray, alpha: float, target: float | None = None, mu=None):
    R = np.asarray(scen, float)
    S, n = R.shape
    has_t = target is not None
    lo = float((-R).min())
    # variables: w (n), v' (1), u (S), slack per scenario row (S), [slack for the return target]
    nv = n + 1 + 2 * S + (1 if has_t else 0)
    rows = S + 1 + (1 if has_t else 0)
    A = np.zeros((rows, nv))
    b = np.zeros(rows)
    # u_s + r_sᵀw + v' − slack_s = −ℓ
    A[:S, :n] = R
    A[:S, n] = 1
    A[:S, n + 1 : n + 1 + S] = np.eye(S)
    A[:S, n + 1 + S : n + 1 + 2 * S] = -np.eye(S)
    b[:S] = -lo
    A[S, :n] = 1
    b[S] = 1
    if has_t:
        A[S + 1, :n] = mu
        A[S + 1, -1] = -1
        b[S + 1] = target
    c = np.zeros(nv)
    c[n] = 1
    c[n + 1 : n + 1 + S] = 1 / ((1 - alpha) * S)
    return A, b, c, lo


def _resid(A, b, x) -> float:
    return float(np.abs(A @ x - b).max() / (1 + np.abs(b).max()))


def min_cvar(scen, alpha: float = 0.95, target: float | None = None, mu=None) -> CVaRResult:
    R = np.asarray(scen, float) * 100
    S, n = R.shape
    A, b, c, lo = standard_form(R, alpha, None if target is None else target * 100, mu)
    solver = _lp()
    res = solver.solve(A, b, c)
    if res.status != "optimal":
        # The LP is highly degenerate (most u_s end at zero together with their slacks), and the interior-point
        # method sometimes stops a little short, with a primal residual around 1e-6. Without the row and column
        # scaling it usually gets there; keep whichever answer is closer to feasible.
        alt = solver.solve(A, b, c, scale=False)
        if alt.status == "optimal" or _resid(A, b, alt.x) < _resid(A, b, res.x):
            res = alt
    x = res.x
    w = np.maximum(x[:n], 0)
    w /= w.sum()
    return CVaRResult(w, float(x[n] + lo) / 100, float(res.objective + lo) / 100, res.status, res.iterations, _resid(A, b, x))
