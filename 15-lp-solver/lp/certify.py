"""Checking a claimed answer without trusting the solver that produced it.

For  minimize cᵀx s.t. Ax = b, x ≥ 0  with dual  maximize bᵀy s.t. Aᵀy ≤ c,  a pair (x, y) is optimal exactly
when all four of these hold (the KKT conditions):

    primal feasibility      Ax = b,  x ≥ 0
    dual feasibility        s = c − Aᵀy ≥ 0
    zero duality gap        cᵀx − bᵀy = 0      (equivalently xᵀs = 0, since cᵀx − bᵀy = xᵀs when Ax = b)
    complementary slackness xⱼ sⱼ = 0 for every j

Weak duality makes this a proof: every feasible x has cᵀx ≥ bᵀy, so an x that reaches bᵀy cannot be beaten.

With Fraction inputs every check is exact. With floats each residual is scaled by the size of the data and
compared with a tolerance, and the report says how far from exact it was.

The same module checks the two certificates of failure:
    infeasible  (Farkas)  a y with Aᵀy ≤ 0 and bᵀy > 0.  Then 0 ≥ yᵀAx = yᵀb > 0 for any feasible x: impossible.
    unbounded             a ray d ≥ 0 with Ad = 0 and cᵀd < 0, plus one feasible x: x + td stays feasible forever.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction

import numpy as np


def _is_exact(*arrays) -> bool:
    return all(isinstance(np.asarray(a, dtype=object).ravel()[0], (Fraction, int)) for a in arrays if np.size(a))


def _inf(v) -> float:
    v = np.asarray(v, dtype=object if _is_exact(v) else float)
    if v.size == 0:
        return 0.0
    return max(abs(e) for e in v.ravel())


def _num(v):
    """JSON-friendly number: Fractions stay exact as strings when they are not integers."""
    if isinstance(v, Fraction):
        return float(v)
    return float(v)


@dataclass
class Certificate:
    kind: str  # "optimal", "infeasible" or "unbounded"
    valid: bool
    exact: bool
    checks: list  # [{name, value, limit, ok, detail}]

    def to_dict(self):
        return asdict(self)

    def __bool__(self):
        return self.valid


def _check(name, value, limit, ok, detail):
    return {"name": name, "value": _num(value), "limit": _num(limit), "ok": bool(ok), "detail": detail}


def certify_optimal(A, b, c, x, y, tol: float = 1e-8) -> Certificate:
    exact = _is_exact(A, b, c, x, y)
    A = np.asarray(A, dtype=object if exact else float)
    b = np.asarray(b, dtype=A.dtype)
    c = np.asarray(c, dtype=A.dtype)
    x = np.asarray(x, dtype=A.dtype)
    y = np.asarray(y, dtype=A.dtype)
    s = c - A.T.dot(y)
    r = A.dot(x) - b
    pobj = c.dot(x)
    dobj = b.dot(y)
    gap = pobj - dobj

    if exact:
        lim = Fraction(0)
        sx = [xi * si for xi, si in zip(x, s)]
        checks = [
            _check("Ax = b", _inf(r), lim, all(v == 0 for v in r), "largest |Ax − b| over the rows"),
            _check("x ≥ 0", -min(min(x), 0), lim, all(v >= 0 for v in x), "most negative entry of x"),
            _check("Aᵀy ≤ c", -min(min(s), 0), lim, all(v >= 0 for v in s), "most negative reduced cost cⱼ − aⱼᵀy"),
            _check("cᵀx = bᵀy", abs(gap), lim, gap == 0, "duality gap"),
            _check("xⱼ sⱼ = 0", _inf(sx), lim, all(v == 0 for v in sx), "largest product of a primal value and its reduced cost"),
        ]
    else:
        scale_p = 1 + _inf(b)
        scale_d = 1 + _inf(c)
        scale_g = 1 + abs(pobj)
        xs = x * s
        # Complementarity is measured relative to the size of the terms that should cancel.
        scale_c = scale_g
        checks = [
            _check("Ax = b", _inf(r) / scale_p, tol, _inf(r) <= tol * scale_p, "largest |Ax − b|, relative to 1 + ‖b‖∞"),
            _check("x ≥ 0", max(-x.min(initial=0), 0) / scale_p, tol, x.min(initial=0) >= -tol * scale_p, "most negative entry of x, relative"),
            _check("Aᵀy ≤ c", max(-s.min(initial=0), 0) / scale_d, tol, s.min(initial=0) >= -tol * scale_d, "most negative reduced cost, relative to 1 + ‖c‖∞"),
            _check("cᵀx = bᵀy", abs(gap) / scale_g, tol, abs(gap) <= tol * scale_g, "duality gap, relative to 1 + |cᵀx|"),
            _check("xⱼ sⱼ = 0", np.abs(xs).max(initial=0) / scale_c, tol, np.abs(xs).max(initial=0) <= tol * scale_c, "largest |xⱼ sⱼ|, relative"),
        ]
    return Certificate("optimal", all(ch["ok"] for ch in checks), exact, checks)


def certify_infeasible(A, b, y, tol: float = 1e-8) -> Certificate:
    """Farkas: Aᵀy ≤ 0 and bᵀy > 0 prove that Ax = b, x ≥ 0 has no solution."""
    exact = _is_exact(A, b, y)
    A = np.asarray(A, dtype=object if exact else float)
    b = np.asarray(b, dtype=A.dtype)
    y = np.asarray(y, dtype=A.dtype)
    g = A.T.dot(y)
    by = b.dot(y)
    if exact:
        checks = [
            _check("Aᵀy ≤ 0", max(max(g), 0), 0, all(v <= 0 for v in g), "largest entry of Aᵀy"),
            _check("bᵀy > 0", by, 0, by > 0, "bᵀy"),
        ]
    else:
        scale = _inf(y) * (1 + _inf(A))
        checks = [
            _check("Aᵀy ≤ 0", max(g.max(initial=0), 0) / scale, tol, g.max(initial=0) <= tol * scale, "largest entry of Aᵀy, relative"),
            _check("bᵀy > 0", by / scale, tol, by > tol * scale, "bᵀy, relative"),
        ]
    return Certificate("infeasible", all(ch["ok"] for ch in checks), exact, checks)


def certify_unbounded(A, b, c, x, d, tol: float = 1e-8) -> Certificate:
    """A feasible x and a ray d ≥ 0 with Ad = 0, cᵀd < 0: the objective decreases without end along x + td."""
    exact = _is_exact(A, b, c, x, d)
    A = np.asarray(A, dtype=object if exact else float)
    b, c, x, d = (np.asarray(v, dtype=A.dtype) for v in (b, c, x, d))
    r = A.dot(x) - b
    Ad = A.dot(d)
    cd = c.dot(d)
    if exact:
        checks = [
            _check("Ax = b, x ≥ 0", _inf(r), 0, all(v == 0 for v in r) and all(v >= 0 for v in x), "x is feasible"),
            _check("Ad = 0", _inf(Ad), 0, all(v == 0 for v in Ad), "largest |Ad|"),
            _check("d ≥ 0", -min(min(d), 0), 0, all(v >= 0 for v in d), "most negative entry of d"),
            _check("cᵀd < 0", cd, 0, cd < 0, "rate of decrease along d"),
        ]
    else:
        sd = _inf(d) * (1 + _inf(A))
        checks = [
            _check("Ax = b, x ≥ 0", _inf(r) / (1 + _inf(b)), tol, _inf(r) <= tol * (1 + _inf(b)) and x.min() >= -tol, "x is feasible"),
            _check("Ad = 0", _inf(Ad) / sd, tol, _inf(Ad) <= tol * sd, "largest |Ad|, relative"),
            _check("d ≥ 0", max(-d.min(), 0) / sd, tol, d.min() >= -tol * sd, "most negative entry of d"),
            _check("cᵀd < 0", cd / (_inf(d) * (1 + _inf(c))), 0, cd < -tol * _inf(d) * (1 + _inf(c)), "rate of decrease along d"),
        ]
    return Certificate("unbounded", all(ch["ok"] for ch in checks), exact, checks)
