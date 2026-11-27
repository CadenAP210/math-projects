"""A dual active-set solver for small convex quadratic programs (Goldfarb and Idnani, 1983).

    minimize ½ xᵀGx + aᵀx   subject to   Eᵀx = e  (equalities),   Cᵀx ≥ c  (inequalities),   G ≻ 0.

A primal active-set method needs a feasible starting point. The dual method doesn't: it starts at the
unconstrained minimiser x = −G⁻¹a, which is dual feasible (all multipliers zero), and repeatedly picks the
most violated constraint p and walks toward satisfying it while keeping the KKT conditions for the active
set A. With N the active normals and n_p the new one, the step direction solves

    [G   N] [z]   [n_p]           z: how x moves,
    [Nᵀ  0] [r] = [ 0 ]           r: how the active multipliers change (u_A ← u_A − t r, u_p ← t).

The step length is the smaller of the full step t₂ = −s_p/(zᵀn_p), which makes p active, and the partial step
t₁ = min u_j/r_j over active inequalities with r_j > 0, which drops a constraint whose multiplier would turn
negative. If z = 0 the new normal is a combination of the active ones and only the multipliers move. If
neither step exists the problem is infeasible. Each full step strictly raises the objective, and the
objective of a given active set is fixed, so no active set repeats and the method finishes.

The KKT block is solved by its Schur complement with a Cholesky factor of G (L Lᵀ = G):
    M = L⁻¹N,  v = L⁻¹n_p,  (MᵀM) r = Mᵀv,  z = L⁻ᵀ(v − M r).
For portfolio problems (a few dozen variables) that is cheap enough to redo from scratch at every step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class QPResult:
    x: np.ndarray
    status: str  # optimal | infeasible
    objective: float
    active: list[int]  # indices into the stacked constraints [E | C]
    multipliers: np.ndarray  # one per stacked constraint (0 when inactive)
    iterations: int


def _tri_solve(L, B, lower=True):
    # numpy has no triangular solve; for these sizes a general solve on the triangle is fine
    return np.linalg.solve(L if lower else L.T, B)


def solve(G, a, E=None, e=None, C=None, c=None, tol: float = 1e-11, max_iter: int = 2000) -> QPResult:
    G = np.asarray(G, float)
    a = np.asarray(a, float)
    n = len(a)
    E = np.zeros((n, 0)) if E is None else np.asarray(E, float).reshape(n, -1)
    C = np.zeros((n, 0)) if C is None else np.asarray(C, float).reshape(n, -1)
    e = np.zeros(0) if e is None else np.atleast_1d(np.asarray(e, float))
    c = np.zeros(0) if c is None else np.atleast_1d(np.asarray(c, float))
    me, mi = E.shape[1], C.shape[1]
    Nall = np.hstack([E, C])
    ball = np.r_[e, c]
    L = np.linalg.cholesky(G)
    Linv = np.linalg.inv(L)  # n ≤ ~100, so forming L⁻¹ once is simpler than repeated triangular solves
    x = -(Linv.T @ (Linv @ a))
    active: list[int] = []
    sign: dict[int, float] = {}  # equalities may be approached from either side
    u: dict[int, float] = {}
    scale = 1.0 + np.abs(Nall).max(initial=0.0) * (1 + np.abs(ball).max(initial=0.0))
    it = 0

    def direction(normal):
        v = Linv @ normal
        if not active:
            return Linv.T @ v, np.zeros(0)
        N = np.column_stack([Nall[:, k] * sign.get(k, 1.0) for k in active])
        M = Linv @ N
        r = np.linalg.solve(M.T @ M, M.T @ v)
        resid = v - M @ r
        if np.linalg.norm(resid) <= 1e-9 * np.linalg.norm(v):
            # the new normal lies in the span of the active ones: x cannot move, only the multipliers can
            return np.zeros_like(v), r
        return Linv.T @ resid, r

    def slack(k):
        return sign.get(k, 1.0) * (Nall[:, k] @ x - ball[k])

    pending_eq = list(range(me))
    while it < max_iter:
        # pick the next constraint to satisfy: equalities first, then the most violated inequality
        if pending_eq:
            p = pending_eq.pop(0)
            sign[p] = 1.0 if Nall[:, p] @ x - ball[p] <= 0 else -1.0
        else:
            s_in = np.array([Nall[:, me + j] @ x - ball[me + j] for j in range(mi)])
            if mi == 0:
                break
            s_in[[k - me for k in active if k >= me]] = np.inf
            j = int(np.argmin(s_in))
            if s_in[j] >= -tol * scale:
                break
            p = me + j
            sign[p] = 1.0
        up = 0.0
        while True:
            it += 1
            if it > max_iter:
                break
            normal = Nall[:, p] * sign[p]
            z, r = direction(normal)
            sp = slack(p)
            # partial step: an active inequality's multiplier hits zero
            t1, drop = np.inf, None
            for idx, k in enumerate(active):
                if k >= me and r[idx] > tol:
                    tk = u[k] / r[idx]
                    if tk < t1:
                        t1, drop = tk, idx
            zn = z @ normal
            t2 = -sp / zn if zn > 0 else np.inf
            if np.isinf(t1) and np.isinf(t2):
                return QPResult(x, "infeasible", float(0.5 * x @ G @ x + a @ x), active, np.zeros(me + mi), it)
            t = min(t1, t2)
            if np.isfinite(t2):
                x = x + t * z
            for idx, k in enumerate(active):
                u[k] -= t * r[idx]
            up += t
            if t == t2:
                active.append(p)
                u[p] = up
                break
            k = active.pop(drop)
            u.pop(k)
    mult = np.zeros(me + mi)
    for k in active:
        mult[k] = u[k] * sign.get(k, 1.0)
    return QPResult(x, "optimal", float(0.5 * x @ G @ x + a @ x), sorted(active), mult, it)


def portfolio(Sigma, mu=None, target: float | None = None, lb=0.0, ub=np.inf, risk_aversion: float | None = None) -> QPResult:
    """minimize wᵀΣw (or wᵀΣw − (2/λ)·μᵀw, the same as maximising μᵀw − (λ/2)·wᵀΣw, when risk_aversion λ is
    given) subject to Σw = 1, lb ≤ w ≤ ub and,
    if target is given, μᵀw ≥ target."""
    Sigma = np.asarray(Sigma, float)
    n = len(Sigma)
    a = np.zeros(n) if risk_aversion is None else -np.asarray(mu, float) / risk_aversion
    cols, rhs = [], []
    if target is not None:
        cols.append(np.asarray(mu, float))
        rhs.append(target)
    lb = np.broadcast_to(np.asarray(lb, float), n)
    ub = np.broadcast_to(np.asarray(ub, float), n)
    for i in range(n):
        if np.isfinite(lb[i]):
            v = np.zeros(n)
            v[i] = 1
            cols.append(v)
            rhs.append(lb[i])
        if np.isfinite(ub[i]):
            v = np.zeros(n)
            v[i] = -1
            cols.append(v)
            rhs.append(-ub[i])
    C = np.column_stack(cols) if cols else None
    return solve(2 * Sigma, 2 * a if risk_aversion is not None else a, np.ones((n, 1)), [1.0], C, np.array(rhs))
