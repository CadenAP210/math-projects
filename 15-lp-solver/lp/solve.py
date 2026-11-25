"""One entry point for both methods, always returning a checked certificate.

    solve_lp(A, b, c, method="simplex" | "ipm")

Whatever the method says, the answer is only reported as proved if the certificate checker in certify.py
accepts it. For the interior-point method, infeasible and unbounded problems are settled by two auxiliary
problems that are always feasible and bounded, so their own optimal duals are the certificates:

    primal phase I   minimize Σ(p + q)  s.t.  Ax + p − q = b,  x, p, q ≥ 0.
                     Optimum > 0 ⇒ its multipliers y satisfy Aᵀy ≤ 0, |y| ≤ 1, bᵀy = optimum > 0 (Farkas).
    dual phase I     minimize Σt  s.t.  Aᵀy − t ≤ c,  t ≥ 0,  y free.
                     Optimum > 0 ⇒ its multipliers d ≥ 0 satisfy Ad = 0, d ≤ 1, cᵀd = −optimum < 0, a ray.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import ipm, simplex
from .certify import Certificate, certify_infeasible, certify_optimal, certify_unbounded


@dataclass
class LPSolution:
    status: str
    method: str
    x: np.ndarray | None
    y: np.ndarray | None
    objective: object
    iterations: int
    certificate: Certificate | None
    detail: object = None  # SimplexResult or IPMResult


def _phase1_primal(A, b):
    m, n = A.shape
    I = np.eye(m)
    Aa = np.hstack([A, I, -I])
    c = np.concatenate([np.zeros(n), np.ones(2 * m)])
    r = ipm.solve(Aa, b, c)
    return r, r.objective


def _phase1_dual(A, c):
    m, n = A.shape
    # Variables (y⁺, y⁻, t, slack) with Aᵀy⁺ − Aᵀy⁻ − t + slack = c.
    I = np.eye(n)
    Aa = np.hstack([A.T, -A.T, -I, I])
    cost = np.concatenate([np.zeros(2 * m), np.ones(n), np.zeros(n)])
    r = ipm.solve(Aa, c, cost)
    return r, r.objective


def solve_lp(A, b, c, method: str = "ipm", rule: str = "bland", tol: float = 1e-8, **kw) -> LPSolution:
    if method == "simplex":
        r = simplex.solve(A, b, c, rule=rule, **kw)
        exact = r.exact
        t = 0 if exact else tol
        if r.status == "optimal":
            cert = certify_optimal(A, b, c, r.x, r.y, tol=max(t, 1e-12))
        elif r.status == "infeasible":
            cert = certify_infeasible(A, b, r.y, tol=max(t, 1e-12))
        elif r.status == "unbounded":
            cert = certify_unbounded(A, b, c, r.x, r.ray, tol=max(t, 1e-12))
        else:
            cert = None
        return LPSolution(r.status, "simplex", r.x, r.y, r.objective, r.n_pivots, cert, r)

    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    r = ipm.solve(A, b, c, **kw)
    if r.status == "optimal":
        cert = certify_optimal(A, b, c, r.x, r.y, tol=tol)
        if cert.valid:
            return LPSolution("optimal", "ipm", r.x, r.y, r.objective, r.iterations, cert, r)
    p1, v1 = _phase1_primal(A, b)
    scale = 1 + np.abs(b).max(initial=0)
    if p1.status == "optimal" and v1 > 1e-7 * scale:
        y = p1.y / np.abs(p1.y).max()
        cert = certify_infeasible(A, b, y, tol=1e-7)
        return LPSolution("infeasible", "ipm", None, y, None, r.iterations + p1.iterations, cert, r)
    d1, v2 = _phase1_dual(A, c)
    if d1.status == "optimal" and v2 > 1e-7 * (1 + np.abs(c).max(initial=0)):
        # The multipliers λ of "Aᵀy − t + slack = c" satisfy λ ≤ 0, Aλ = 0 and cᵀλ = optimum, so d = −λ.
        d = -d1.y / np.abs(d1.y).max()
        x_feas = p1.x[: A.shape[1]]
        cert = certify_unbounded(A, b, c, x_feas, d, tol=1e-7)
        return LPSolution("unbounded", "ipm", x_feas, None, None, r.iterations + p1.iterations + d1.iterations, cert, r)
    cert = certify_optimal(A, b, c, r.x, r.y, tol=tol) if r.status == "optimal" else None
    return LPSolution(r.status, "ipm", r.x, r.y, r.objective, r.iterations, cert, r)
