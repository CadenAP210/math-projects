"""The tableau simplex method, two-phase, with a choice of pivot rule.

The tableau holds B⁻¹A and B⁻¹b for the current basis B, plus the reduced costs rⱼ = cⱼ − c_Bᵀ B⁻¹ aⱼ.
A basis is optimal when every rⱼ ≥ 0. Otherwise a column with rⱼ < 0 enters, the ratio test picks the row
whose basic variable hits zero first, and one Gauss–Jordan pivot moves to the neighbouring vertex.

Works on NumPy arrays of Fractions (every pivot exact, so the certificate can be checked with = instead of ≈)
or of floats (fast, tolerance-based).

Pivot rules
    bland     entering: the lowest-index column with rⱼ < 0; leaving: ties go to the lowest-index basic
              variable. Bland (1977) proved this never cycles.
    dantzig   entering: the most negative rⱼ ("largest coefficient"); Klee and Minty (1972) built cubes where
              it visits all 2ⁿ vertices. Can cycle on degenerate problems.
    steepest  entering: the column that decreases the objective fastest per unit of distance moved, the
              largest rⱼ² / (1 + ‖B⁻¹aⱼ‖²). Fewer pivots in practice, more work per pivot.

The dual solution comes out of the final tableau for free: y = (B⁻¹)ᵀ c_B, read off the reduced costs of
the columns that formed the starting identity basis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

RULES = ("bland", "dantzig", "steepest")


@dataclass
class Pivot:
    phase: int
    entering: int
    leaving: int  # the variable that left the basis
    row: int
    ratio: object
    objective: object


@dataclass
class SimplexResult:
    status: str  # optimal | infeasible | unbounded | cycling | pivot_limit
    x: np.ndarray | None = None
    y: np.ndarray | None = None  # dual solution (optimal), or Farkas certificate (infeasible)
    ray: np.ndarray | None = None  # direction of unboundedness
    objective: object = None
    basis: list = field(default_factory=list)
    pivots: list = field(default_factory=list)
    phase1_pivots: int = 0
    phase2_pivots: int = 0
    path: list = field(default_factory=list)  # x (structural part) at every vertex visited in phase II
    redundant_rows: list = field(default_factory=list)
    exact: bool = False

    @property
    def n_pivots(self):
        return self.phase1_pivots + self.phase2_pivots


class Tableau:
    def __init__(self, T, rhs, basis, exact, eps):
        self.T = T
        self.rhs = rhs
        self.basis = basis
        self.exact = exact
        self.eps = eps

    def pivot(self, p: int, j: int):
        T, rhs = self.T, self.rhs
        piv = T[p, j]
        T[p] = T[p] / piv
        rhs[p] = rhs[p] / piv
        col = T[:, j].copy()
        col[p] = 0
        rows = np.flatnonzero(col != 0)
        if len(rows):
            T[rows] -= np.outer(col[rows], T[p])
            rhs[rows] -= col[rows] * rhs[p]
            if not self.exact:
                T[rows, j] = 0.0
        self.basis[p] = j

    def x(self, n):
        zero = Fraction(0) if self.exact else 0.0
        x = np.array([zero] * n, dtype=object) if self.exact else np.zeros(n)
        for i, j in enumerate(self.basis):
            if j < n:
                x[j] = self.rhs[i]
        return x


def _reduced(cost, tab: Tableau):
    cB = cost[tab.basis]
    return cost - cB.dot(tab.T), cB.dot(tab.rhs)


def _choose_entering(r, allowed, tab: Tableau, rule: str):
    eps = tab.eps
    ra = r[allowed]
    neg = np.flatnonzero(ra < -eps) if not tab.exact else np.array([k for k, v in enumerate(ra) if v < 0], dtype=int)
    if len(neg) == 0:
        return None
    cand = np.asarray(allowed)[neg]
    if rule == "bland":
        return int(cand[0])
    if rule == "dantzig":
        vals = r[cand]
        best = min(vals)
        return int(cand[next(k for k, v in enumerate(vals) if v == best)])
    if rule == "steepest":
        cols = tab.T[:, cand]
        score = (r[cand] * r[cand]) / (1 + (cols * cols).sum(axis=0))
        best = max(score)
        return int(cand[next(k for k, v in enumerate(score) if v == best)])
    raise ValueError(f"unknown pivot rule {rule!r}; choose from {RULES}")


def _ratio_test(tab: Tableau, j: int):
    T, rhs, eps = tab.T, tab.rhs, tab.eps
    col = T[:, j]
    rows = np.flatnonzero(col > eps) if not tab.exact else np.array([i for i, v in enumerate(col) if v > 0], dtype=int)
    if len(rows) == 0:
        return None, None
    q = rhs[rows] / col[rows]
    best = min(q)
    if tab.exact:
        tied = [i for i, v in zip(rows, q) if v == best]
    else:
        tied = list(rows[q <= best + eps * (1 + abs(best))])
    # Ties: the lowest-index leaving variable (Bland's second half; also the textbook convention).
    p = min(tied, key=lambda i: tab.basis[i])
    return int(p), best


def _run_phase(tab, cost, allowed, rule, phase, result, max_pivots, n_struct, record_path):
    seen = {tuple(sorted(tab.basis))}
    while True:
        r, z = _reduced(cost, tab)
        j = _choose_entering(r, allowed, tab, rule)
        if j is None:
            return "optimal", r, z
        p, ratio = _ratio_test(tab, j)
        if p is None:
            return ("unbounded", j), r, z
        if result.n_pivots >= max_pivots:
            return "pivot_limit", r, z
        leaving = tab.basis[p]
        tab.pivot(p, j)
        if phase == 1:
            result.phase1_pivots += 1
        else:
            result.phase2_pivots += 1
        _, z_new = _reduced(cost, tab)
        result.pivots.append(Pivot(phase, j, leaving, p, ratio, z_new))
        if record_path and phase == 2:
            result.path.append(tab.x(n_struct))
        key = tuple(sorted(tab.basis))
        if key in seen and rule != "bland" and ratio == 0:
            # A degenerate pivot returned to a basis already visited: the method is going round in circles.
            return "cycling", r, z
        seen.add(key)


def solve(A, b, c, rule: str = "bland", max_pivots: int = 100_000, record_path: bool = False) -> SimplexResult:
    """minimize cᵀx subject to Ax = b, x ≥ 0."""
    exact = np.asarray(A).dtype == object
    dt = object if exact else float
    A = np.array(A, dtype=dt)
    b = np.array(b, dtype=dt)
    c = np.array(c, dtype=dt)
    m, n = A.shape
    zero = Fraction(0) if exact else 0.0
    one = Fraction(1) if exact else 1.0
    eps = 0 if exact else 1e-9

    # Make b ≥ 0 by flipping rows; remember the flips to fix the sign of the dual.
    flip = np.array([-one if bi < 0 else one for bi in b], dtype=dt)
    A = A * flip[:, None]
    b = b * flip

    # Start from any column that already is a unit vector eᵢ, else an artificial. Columns are scanned from the
    # right so that slack columns (appended last by the conversion) win over structural ones: the textbook
    # start at the origin, which is also where the Klee–Minty construction expects to begin.
    init = [None] * m
    for j in reversed(range(n)):
        col = A[:, j]
        nz = [i for i in range(m) if col[i] != 0]
        if len(nz) == 1 and col[nz[0]] == 1 and init[nz[0]] is None:
            init[nz[0]] = j
    art_rows = [i for i in range(m) if init[i] is None]
    n_art = len(art_rows)
    T = np.concatenate([A, np.zeros((m, n_art), dtype=dt) if not exact else np.full((m, n_art), zero, dtype=object)], axis=1)
    for k, i in enumerate(art_rows):
        T[i, n + k] = one
        init[i] = n + k
    tab = Tableau(T, b.copy(), list(init), exact, eps)
    res = SimplexResult("optimal", exact=exact)
    all_cols = list(range(n + n_art))
    struct = list(range(n))

    if n_art:
        w = np.array([zero] * n + [one] * n_art, dtype=dt)
        status, r, z = _run_phase(tab, w, all_cols, rule, 1, res, max_pivots, n, False)
        if status == "pivot_limit":
            res.status = "pivot_limit"
            return res
        if z > (0 if exact else 1e-9 * (1 + float(np.abs(b).max(initial=0)))):
            # Phase I optimum > 0: no feasible point. Its dual is a Farkas certificate.
            y1 = np.array([w[init[i]] - r[init[i]] for i in range(m)], dtype=dt)
            res.status = "infeasible"
            res.y = y1 * flip
            res.basis = list(tab.basis)
            return res
        # Push artificials still in the basis (at value zero) out, or mark their rows redundant.
        for p in range(m):
            if tab.basis[p] >= n:
                j = next((j for j in range(n) if abs(tab.T[p, j]) > eps), None)
                if j is None:
                    res.redundant_rows.append(p)
                else:
                    tab.pivot(p, j)
                    res.phase1_pivots += 1

    cost = np.concatenate([c, np.array([zero] * n_art, dtype=dt)])
    if record_path:
        res.path.append(tab.x(n))
    status, r, z = _run_phase(tab, cost, struct, rule, 2, res, max_pivots, n, record_path)
    res.basis = list(tab.basis)
    x = tab.x(n)
    if isinstance(status, tuple):  # unbounded
        _, j = status
        d = np.array([zero] * n, dtype=object) if exact else np.zeros(n)
        d[j] = one
        for i, bj in enumerate(tab.basis):
            if bj < n:
                d[bj] = -tab.T[i, j]
        res.status, res.x, res.ray = "unbounded", x, d
        return res
    res.status = status
    res.x = x
    res.objective = c.dot(x)
    y = np.array([cost[init[i]] - r[init[i]] for i in range(m)], dtype=dt)
    res.y = y * flip
    return res
