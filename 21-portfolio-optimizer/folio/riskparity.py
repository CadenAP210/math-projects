"""Equal risk contribution (risk parity) weights.

Each asset's share of portfolio variance is RC_i = w_i (Σw)_i / wᵀΣw. Asking for RC_i = b_i (budgets summing
to 1, here all 1/n) is a non-convex system in w, but Spinu (2013) noticed it is the optimality condition of a
strictly convex problem in y > 0:

    minimize  f(y) = ½ yᵀΣy − Σ b_i ln y_i,     ∇f = Σy − b/y = 0  ⇔  y_i (Σy)_i = b_i,

so w = y/1ᵀy has risk contributions exactly b. Newton's method on f, with the Hessian Σ + diag(b/y²) and a
backtracking step that keeps y positive, converges in a handful of iterations.
"""

from __future__ import annotations

import numpy as np


def erc(Sigma, budgets=None, tol: float = 1e-12, max_iter: int = 100):
    Sigma = np.asarray(Sigma, float)
    n = len(Sigma)
    b = np.full(n, 1 / n) if budgets is None else np.asarray(budgets, float) / np.sum(budgets)
    y = b / np.sqrt(np.diag(Sigma))  # inverse-volatility start
    y *= np.sqrt(b.sum() / (y @ Sigma @ y))
    f = lambda v: 0.5 * v @ Sigma @ v - b @ np.log(v)  # noqa: E731
    it = 0
    for it in range(1, max_iter + 1):
        g = Sigma @ y - b / y
        H = Sigma + np.diag(b / y**2)
        step = np.linalg.solve(H, g)
        dec = g @ step  # Newton decrement squared
        if dec / 2 < tol:
            break
        t = 1.0
        while np.any(y - t * step <= 0):
            t *= 0.5
        fy = f(y)
        while f(y - t * step) > fy - 0.25 * t * dec:
            t *= 0.5
        y = y - t * step
    w = y / y.sum()
    return w, it
