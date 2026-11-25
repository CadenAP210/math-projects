"""Compressed sensing: recover a sparse vector from fewer linear measurements than unknowns.

The problem   y = A x₀,  A is m × n with m < n,  x₀ has k nonzeros.
L0 (fewest nonzeros) is combinatorial; its convex relaxation is the L1 problem. Basis pursuit solves
min ‖x‖₁ s.t. Ax = y exactly (an LP), and the LASSO form

    minimize  F(x) = ½‖Ax − y‖² + λ‖x‖₁

is solved here by proximal gradient. With L ≥ ‖A‖² (the Lipschitz constant of the smooth part's gradient), one
ISTA step is a gradient step followed by the prox of λ‖·‖₁, which is soft thresholding:

    x⁺ = S_{λ/L}(x − Aᵀ(Ax − y)/L),    S_t(v) = sign(v) max(|v| − t, 0).

ISTA gets F(x_k) − F* ≤ L‖x₀ − x*‖² / (2k). FISTA (Beck and Teboulle) adds Nesterov momentum and gets
2L‖x₀ − x*‖² / (k + 1)². Both are measured against each other in the tests and the analysis script.

Columns of A are scaled to unit norm. Without it, λ penalizes coefficients unevenly and the step size is set by
the largest column, which is the pitfall the project brief warns about.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import erf, exp, pi, sqrt

import numpy as np


# ---------------------------------------------------------------- measurement operators


class Operator:
    """A linear map given by its action and its adjoint."""

    shape: tuple[int, int]

    def matvec(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def rmatvec(self, y: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def norm_squared(self, iters: int = 60, seed: int = 0) -> float:
        """‖A‖² by power iteration on AᵀA, nudged up 1% so the step 1/L stays safe."""
        v = np.random.default_rng(seed).normal(size=self.shape[1])
        v /= np.linalg.norm(v)
        s = 0.0
        for _ in range(iters):
            w = self.rmatvec(self.matvec(v))
            s = float(np.linalg.norm(w))
            if s == 0:
                return 0.0
            v = w / s
        return 1.01 * s


class Dense(Operator):
    def __init__(self, A: np.ndarray):
        self.A = np.asarray(A, dtype=float)
        self.shape = self.A.shape

    def matvec(self, x):
        return self.A @ x

    def rmatvec(self, y):
        return self.A.T @ y


def gaussian(m: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """An m × n Gaussian matrix with each column scaled to unit norm."""
    A = rng.normal(size=(m, n))
    return A / np.linalg.norm(A, axis=0)


def fwht(x: np.ndarray) -> np.ndarray:
    """Fast Walsh–Hadamard transform along the last axis (unnormalized, length a power of 2): O(n log n)."""
    x = np.array(x, dtype=float)
    n = x.shape[-1]
    if n & (n - 1):
        raise ValueError("length must be a power of 2")
    h = 1
    while h < n:
        v = x.reshape(x.shape[:-1] + (n // (2 * h), 2, h))
        a = v[..., 0, :].copy()
        v[..., 0, :] += v[..., 1, :]
        v[..., 1, :] = a - v[..., 1, :]
        h *= 2
    return x


class Composed(Operator):
    """x ↦ A(Sᵀ x) for an orthonormal synthesis S: measuring an image through its wavelet coefficients."""

    def __init__(self, measure: Operator, synth, analyze):
        self.measure, self.synth, self.analyze = measure, synth, analyze
        self.shape = measure.shape

    def matvec(self, c):
        return self.measure.matvec(self.synth(c))

    def rmatvec(self, y):
        return self.analyze(self.measure.rmatvec(y))

    def norm_squared(self, iters: int = 60, seed: int = 0) -> float:
        return self.measure.norm_squared(iters, seed)  # an orthonormal factor doesn't change the norm


# ---------------------------------------------------------------- solvers


def soft(v: np.ndarray, t) -> np.ndarray:
    return np.sign(v) * np.maximum(np.abs(v) - t, 0.0)


def objective(op: Operator, y, x, lam, weights=None) -> float:
    w = 1.0 if weights is None else weights
    r = op.matvec(x) - y
    return float(0.5 * r @ r + lam * np.sum(w * np.abs(x)))


@dataclass
class Result:
    x: np.ndarray
    iterations: int
    objective: list = field(default_factory=list)
    snapshots: list = field(default_factory=list)


def ista(op, y, lam, iters=500, x0=None, weights=None, fast=False, L=None, tol=0.0, record=False, every=0):
    """Proximal gradient on ½‖Ax − y‖² + λ Σ wᵢ|xᵢ|. fast=True is FISTA. `weights` (0 or 1 per entry) lets the
    coarse wavelet averages go unpenalized. `every` > 0 stores a copy of x every that many steps."""
    L = op.norm_squared() if L is None else L
    x = np.zeros(op.shape[1]) if x0 is None else np.array(x0, dtype=float)
    thresh = lam / L * (1.0 if weights is None else weights)
    z, t = x.copy(), 1.0
    out = Result(x, 0)
    for k in range(1, iters + 1):
        base = z if fast else x
        x_new = soft(base - op.rmatvec(op.matvec(base) - y) / L, thresh)
        if fast:
            t_new = (1 + sqrt(1 + 4 * t * t)) / 2
            z = x_new + ((t - 1) / t_new) * (x_new - x)
            t = t_new
        change = np.linalg.norm(x_new - x)
        x = x_new
        if record:
            out.objective.append(objective(op, y, x, lam, weights))
        if every and k % every == 0:
            out.snapshots.append(x.copy())
        out.iterations = k
        if tol and change <= tol * max(1.0, np.linalg.norm(x)):
            break
    out.x = x
    return out


def lam_max(op, y, weights=None) -> float:
    """The smallest λ for which x = 0 is optimal: ‖Aᵀy‖_∞ (over the penalized entries)."""
    g = np.abs(op.rmatvec(y))
    if weights is not None:
        g = g[weights > 0]
    return float(g.max())


def continuation(op, y, lam, stages=8, iters=200, weights=None, fast=True, tol=1e-7):
    """Solve for a geometric sequence of λ from λ_max down to `lam`, warm-starting each from the last. Small λ
    from a cold start converges slowly; following the path is far cheaper."""
    L = op.norm_squared()
    x = None
    total = 0
    for lam_k in np.geomspace(max(lam_max(op, y, weights), lam), lam, stages):
        r = ista(op, y, lam_k, iters, x0=x, weights=weights, fast=fast, L=L, tol=tol)
        x, total = r.x, total + r.iterations
    return Result(x, total)


def debias(A: np.ndarray, y: np.ndarray, x: np.ndarray, rel: float = 1e-4) -> np.ndarray:
    """Least squares restricted to the support L1 found. The L1 penalty shrinks every kept entry by about λ;
    refitting on the support removes that bias, and is exact when the support is right."""
    support = np.flatnonzero(np.abs(x) > rel * max(np.abs(x).max(), 1e-300))
    out = np.zeros_like(x)
    if 0 < support.size <= A.shape[0]:
        out[support] = np.linalg.lstsq(A[:, support], y, rcond=None)[0]
    return out


def recover(A: np.ndarray, y: np.ndarray, lam_ratio: float = 1e-4, stages: int = 8, iters: int = 300) -> np.ndarray:
    """Sparse recovery from noiseless measurements: FISTA along the λ path, then debiasing."""
    op = Dense(A)
    lam = lam_ratio * lam_max(op, y)
    return debias(A, y, continuation(op, y, lam, stages=stages, iters=iters).x)


def min_norm(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The naive answer: the least-squares solution of smallest L2 norm, A⁺y."""
    return np.linalg.lstsq(A, y, rcond=None)[0]


def basis_pursuit_lp(A: np.ndarray, y: np.ndarray):
    """min ‖x‖₁ s.t. Ax = y as a standard-form LP, x = u − v with u, v ≥ 0, solved by project 15's
    interior-point method with a checked optimality certificate. Returns (x, certificate)."""
    import sys
    from pathlib import Path

    lp_root = Path(__file__).resolve().parents[2] / "15-lp-solver"
    if str(lp_root) not in sys.path:
        sys.path.insert(0, str(lp_root))
    from lp.solve import solve_lp

    m, n = A.shape
    sol = solve_lp(np.hstack([A, -A]), y, np.ones(2 * n), method="ipm")
    return sol.x[:n] - sol.x[n:], sol.certificate


# ---------------------------------------------------------------- theory


def _gauss_tail_moment(tau: float) -> float:
    """∫_τ^∞ (u − τ)² φ(u) du for the standard normal density φ."""
    phi = exp(-tau * tau / 2) / sqrt(2 * pi)
    Q = 0.5 * (1 - erf(tau / sqrt(2)))
    return (1 + tau * tau) * Q - tau * phi


def l1_transition(rho_n: float) -> float:
    """Where L1 recovery switches from failing to succeeding, as a fraction of measurements m/n, for a vector
    with k = rho_n·n nonzeros (n large, Gaussian A). It is the statistical dimension of the L1 descent cone
    (Amelunxen, Lotz, McCoy and Tropp, 2014), which reproduces Donoho and Tanner's curve:

        δ(ρ) = inf over τ ≥ 0 of  ρ(1 + τ²) + 2(1 − ρ) ∫_τ^∞ (u − τ)² φ(u) du.
    """
    if rho_n <= 0:
        return 0.0
    if rho_n >= 1:
        return 1.0
    # The bracket is convex in τ, so a golden-section search finds the minimum.
    f = lambda tau: rho_n * (1 + tau * tau) + 2 * (1 - rho_n) * _gauss_tail_moment(tau)
    a, b = 0.0, 12.0
    g = (sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(100):
        if f(c) < f(d):
            b, d = d, c
            c = b - g * (b - a)
        else:
            a, c = c, d
            d = a + g * (b - a)
    return f((a + b) / 2)


def transition_curve(deltas: np.ndarray) -> np.ndarray:
    """For each δ = m/n, the largest ρ = k/m that L1 recovers: invert δ(ρ_n) and divide by δ."""
    out = []
    for delta in deltas:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if l1_transition(mid) < delta else (lo, mid)
        out.append(lo / delta)
    return np.array(out)
