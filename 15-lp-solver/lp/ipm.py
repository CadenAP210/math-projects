"""Primal–dual interior-point method with Mehrotra's predictor–corrector.

Solves   minimize ½xᵀQx + cᵀx   subject to   Ax = b,  0 ≤ x ≤ u      (Q = 0 gives a linear program;
                                                                    u may be +∞ entry by entry)

The optimality (KKT) conditions, with multipliers λ for Ax = b, s ≥ 0 for x ≥ 0 and z ≥ 0 for x ≤ u, are

    Ax = b,   x + w = u,   Qx + c − Aᵀλ − s + z = 0,   XSe = 0,   WZe = 0,   (x, w, s, z) ≥ 0.

The method replaces the two complementarity equations by XSe = WZe = μe. As μ → 0 the solutions of the
perturbed system trace the central path into the optimum. Each iteration takes one Newton step on the
perturbed system:

    predictor  solve with μ = 0 ("affine scaling") to see how far a pure Newton step could get,
    centering  σ = (μ_aff / μ)³ : little progress possible → aim back toward the central path,
    corrector  add the second-order term ΔX_aff ΔS_aff e that the linearization dropped, and solve again
               with the same factorization.

Eliminating Δs, Δw and Δz leaves the normal equations  (A H⁻¹ Aᵀ) Δλ = r  with  H = Q + X⁻¹S + W⁻¹Z,
factored once per iteration by Cholesky (see linalg.py for what happens near the boundary).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .certify import certify_infeasible
from .linalg import cho_solve, cholesky


class DenseOperator:
    """A as an explicit matrix."""

    def __init__(self, A):
        self.A = np.asarray(A, dtype=float)
        self.shape = self.A.shape

    def matvec(self, x):
        return self.A @ x

    def rmatvec(self, y):
        return self.A.T @ y

    def normal(self, d):
        """A diag(d) Aᵀ."""
        return (self.A * d) @ self.A.T

    def dense(self):
        return self.A


@dataclass
class Iterate:
    k: int
    mu: float
    primal_res: float
    dual_res: float
    gap: float
    pobj: float
    dobj: float
    alpha_p: float
    alpha_d: float
    sigma: float
    fixed_pivots: int
    x: list | None = None


@dataclass
class IPMResult:
    status: str  # optimal | infeasible | dual_infeasible | iteration_limit | stalled | numerical
    x: np.ndarray
    y: np.ndarray  # λ, the multipliers of Ax = b
    s: np.ndarray
    z: np.ndarray  # multipliers of x ≤ u (zero where u = ∞)
    objective: float
    iterations: int
    history: list = field(default_factory=list)
    farkas: np.ndarray | None = None
    ray: np.ndarray | None = None


def _step(v, dv):
    """Largest α ∈ (0, 1] with v + α dv ≥ 0."""
    neg = dv < 0
    if not np.any(neg):
        return 1.0
    return float(min(1.0, np.min(-v[neg] / dv[neg])))


def equilibrate(A, passes: int = 20):
    """Ruiz scaling: row and column factors R, C with every row and column of R A C having max |entry| ≈ 1."""
    A = np.asarray(A, dtype=float)
    R = np.ones(A.shape[0])
    C = np.ones(A.shape[1])
    As = A.copy()
    for _ in range(passes):
        rmax = np.abs(As).max(axis=1)
        cmax = np.abs(As).max(axis=0)
        r = 1 / np.sqrt(np.where(rmax > 0, rmax, 1.0))
        k = 1 / np.sqrt(np.where(cmax > 0, cmax, 1.0))
        As *= r[:, None] * k
        R *= r
        C *= k
        if np.abs(1 - np.abs(As).max(axis=1)).max(initial=0) < 1e-3 and np.abs(1 - np.abs(As).max(axis=0)).max(initial=0) < 1e-3:
            break
    return As, R, C


def solve(A, b, c, Q=None, u=None, scale: bool = True, **kw) -> IPMResult:
    """Solve, first rescaling rows and columns of a dense A so that the normal equations are better
    conditioned (badly scaled data, like calories in thousands next to vitamins in milligrams, otherwise
    costs iterations). The answer and multipliers are mapped back to the original problem."""
    if not scale or hasattr(A, "normal"):
        return _solve(A, b, c, Q, u, **kw)
    As, R, C = equilibrate(A)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    Qs = None if Q is None else np.asarray(Q, dtype=float) * C[:, None] * C
    us = None if u is None else np.asarray(u, dtype=float) / C
    if kw.get("x0") is not None:
        kw["x0"] = np.asarray(kw["x0"], dtype=float) / C
    r = _solve(As, b * R, c * C, Qs, us, **kw)
    r.x = r.x * C
    r.y = r.y * R
    r.s = r.s / C
    r.z = r.z / C
    if r.farkas is not None:
        r.farkas = r.farkas * R
        r.farkas /= np.abs(r.farkas).max()
    if r.ray is not None:
        r.ray = r.ray * C
        r.ray /= np.abs(r.ray).max()
    for h in r.history:
        if h.x is not None:
            h.x = list(np.asarray(h.x) * C)
    return r


def _solve(
    A,
    b,
    c,
    Q=None,
    u=None,
    tol: float = 1e-9,
    max_iter: int = 100,
    record_x: bool = False,
    reg: float = 1e-12,
    x0=None,
) -> IPMResult:
    op = A if hasattr(A, "normal") else DenseOperator(A)
    m, n = op.shape
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    Q = None if Q is None else np.asarray(Q, dtype=float)
    u = np.full(n, np.inf) if u is None else np.asarray(u, dtype=float)
    bnd = np.isfinite(u)
    ub = np.where(bnd, u, 0.0)
    nb = int(bnd.sum())

    # ---- starting point (Mehrotra 1992): least-norm x and least-squares λ, shifted into the interior
    L, _ = cholesky(op.normal(np.ones(n)) + reg * np.eye(m))
    x = op.rmatvec(cho_solve(L, b))
    lam = cho_solve(L, op.matvec(c))
    s = c - op.rmatvec(lam)
    dx = max(-1.5 * x.min(), 0.0)
    ds = max(-1.5 * s.min(), 0.0)
    x = x + dx
    s = s + ds
    xs = x @ s
    x = x + (0.5 * xs / s.sum() if s.sum() > 0 else 0) + 1e-8
    s = s + (0.5 * xs / x.sum() if x.sum() > 0 else 0) + 1e-8
    if not np.isfinite(x).all() or x.max() == 0:
        x = np.ones(n)
    if nb:
        # Keep bounded variables strictly inside (0, u).
        x = np.where(bnd, np.clip(x, 0.05 * ub, 0.95 * ub), x)
    if x0 is not None:
        # A caller-supplied strictly feasible x (Ax = b, x > 0). Newton steps keep Ax = b exactly, so every
        # iterate stays inside the feasible region; only the dual side starts infeasible.
        x = np.asarray(x0, dtype=float).copy()
        lam = np.zeros(m)
        s = np.full(n, max(1.0, float(np.abs(c).max(initial=0))))
    w = np.where(bnd, ub - x, 1.0)
    z = np.where(bnd, max(float(s.mean()), 1.0), 0.0)
    s = np.maximum(s, 1e-8)

    nb_count = n + nb
    norm_b = 1 + np.abs(b).max(initial=0)
    norm_c = 1 + np.abs(c).max(initial=0)
    history: list[Iterate] = []

    def residuals(x, lam, s, w, z):
        Qx = Q @ x if Q is not None else 0.0
        rp = b - op.matvec(x)
        ru = np.where(bnd, ub - x - w, 0.0)
        rd = c + Qx - op.rmatvec(lam) - s + z
        quad = 0.5 * x @ Qx if Q is not None else 0.0
        pobj = c @ x + quad
        dobj = b @ lam - ub @ z - quad
        return rp, ru, rd, pobj, dobj

    status = "iteration_limit"
    farkas = ray = None
    best = (np.inf, None, None, None, None, None, 0)
    k = 0
    for k in range(max_iter + 1):
        rp, ru, rd, pobj, dobj = residuals(x, lam, s, w, z)
        mu = (x @ s + (w[bnd] @ z[bnd] if nb else 0.0)) / nb_count
        pres = max(np.abs(rp).max(initial=0), np.abs(ru).max(initial=0)) / norm_b
        dres = np.abs(rd).max(initial=0) / norm_c
        gap = abs(pobj - dobj) / (1 + abs(pobj))
        if history:
            history[-1].mu, history[-1].primal_res, history[-1].dual_res = mu, pres, dres
            history[-1].gap, history[-1].pobj, history[-1].dobj = gap, pobj, dobj
        else:
            history.append(Iterate(0, mu, pres, dres, gap, pobj, dobj, 0.0, 0.0, 0.0, 0, list(x) if record_x else None))
        if pres < tol and dres < tol and gap < tol:
            status = "optimal"
            break
        # Keep the best point seen. Very close to the optimum the Newton system is so ill-conditioned that a
        # step can make things worse; when that happens, return the best point instead of the last one.
        merit = max(pres, dres, gap)
        if merit < best[0]:
            best = (merit, x.copy(), lam.copy(), s.copy(), w.copy(), z.copy(), len(history))
        elif best[0] < 1e3 * tol and merit > 1e2 * best[0]:
            _, x, lam, s, w, z, keep = best
            del history[keep:]
            status = "optimal" if best[0] < 1e2 * tol else "stalled"
            break
        # Divergence: an unbounded λ that points in a Farkas direction proves primal infeasibility.
        if hasattr(op, "dense") and np.abs(lam).max() > 1e10 * norm_c:
            y = lam / np.abs(lam).max()
            if certify_infeasible(op.dense(), b, y, tol=1e-6).valid:
                status, farkas = "infeasible", y
                break
        if np.abs(x).max() > 1e10 * norm_b:
            d = x / np.abs(x).max()
            if c @ d < 0 and np.abs(op.matvec(d)).max() < 1e-6:
                status, ray = "dual_infeasible", d
                break
        if k == max_iter:
            break
        # Complementarity has collapsed but the equations are still violated: the method has stalled,
        # which on an infeasible problem is the expected ending.
        if k > 10 and mu < 1e-14 * (1 + abs(pobj)) and (pres > 1e3 * tol or dres > 1e3 * tol):
            status = "stalled"
            break

        # ---- the Newton system, reduced to the normal equations
        hdiag = s / x + np.where(bnd, z / np.where(bnd, w, 1.0), 0.0)
        if Q is None:
            hinv = 1.0 / (hdiag + reg)
            M = op.normal(hinv)
            H_solve = lambda r: hinv * r
            HinvAt = None
        else:
            H = Q + np.diag(hdiag + reg)
            LH, _ = cholesky(H)
            H_solve = lambda r: cho_solve(LH, r)
            At = op.dense().T
            HinvAt = cho_solve(LH, At)
            M = At.T @ HinvAt
        # Dual regularization, relative to each diagonal entry: an absolute shift sized by the largest entry
        # would swamp the small ones once the entries span twenty orders of magnitude.
        M[np.diag_indices_from(M)] *= 1 + reg
        LM, fixed = cholesky(M)

        def direction(rxs, rwz):
            g = -rd + rxs / x - np.where(bnd, (rwz - z * ru) / np.where(bnd, w, 1.0), 0.0)
            Hg = H_solve(g)
            rhs = rp - op.matvec(Hg)
            dlam = cho_solve(LM, rhs)
            # Two rounds of iterative refinement recover digits the ill-conditioned factorization lost.
            for _ in range(2):
                dlam = dlam + cho_solve(LM, rhs - M @ dlam)
            dx_ = Hg + H_solve(op.rmatvec(dlam))
            ds_ = (rxs - s * dx_) / x
            dw_ = np.where(bnd, ru - dx_, 0.0)
            dz_ = np.where(bnd, (rwz - z * dw_) / np.where(bnd, w, 1.0), 0.0)
            return dx_, dlam, ds_, dw_, dz_

        def lengths(dx_, ds_, dw_, dz_):
            ap = min(_step(x, dx_), _step(w[bnd], dw_[bnd]) if nb else 1.0)
            ad = min(_step(s, ds_), _step(z[bnd], dz_[bnd]) if nb else 1.0)
            if Q is not None:
                ap = ad = min(ap, ad)
            return ap, ad

        # predictor
        dxa, dla, dsa, dwa, dza = direction(-x * s, np.where(bnd, -w * z, 0.0))
        apa, ada = lengths(dxa, dsa, dwa, dza)
        mu_aff = ((x + apa * dxa) @ (s + ada * dsa) + (((w + apa * dwa)[bnd]) @ ((z + ada * dza)[bnd]) if nb else 0.0)) / nb_count
        sigma = min(1.0, (mu_aff / mu) ** 3) if mu > 0 else 0.0
        # corrector
        rxs = sigma * mu - x * s - dxa * dsa
        rwz = np.where(bnd, sigma * mu - w * z - dwa * dza, 0.0)
        dx_, dl_, ds_, dw_, dz_ = direction(rxs, rwz)
        ap, ad = lengths(dx_, ds_, dw_, dz_)
        eta = max(0.9, 1.0 - mu) if mu < 1 else 0.9
        eta = min(eta, 0.9999)
        ap, ad = min(1.0, eta * ap), min(1.0, eta * ad)

        x = x + ap * dx_
        w = np.where(bnd, w + ap * dw_, 1.0)
        lam = lam + ad * dl_
        s = s + ad * ds_
        z = np.where(bnd, z + ad * dz_, 0.0)
        if not (np.isfinite(x).all() and np.isfinite(s).all() and np.isfinite(lam).all()):
            status = "numerical"
            break
        history.append(Iterate(k + 1, 0, 0, 0, 0, 0, 0, ap, ad, sigma, fixed, list(x) if record_x else None))

    rp, ru, rd, pobj, dobj = residuals(x, lam, s, w, z)
    return IPMResult(status, x, lam, s, z, float(pobj), len(history) - 1, history, farkas, ray)
