"""LLL lattice basis reduction (Lenstra, Lenstra and Lovász, 1982).

A basis b_1..b_d (rows) has Gram–Schmidt vectors b*_i = b_i − Σ_{j<i} μ_ij b*_j with μ_ij = ⟨b_i, b*_j⟩/⟨b*_j, b*_j⟩.
It is LLL-reduced with parameter δ ∈ (1/4, 1] when
  size-reduced:  |μ_ij| ≤ 1/2 for all j < i, and
  Lovász:        ‖b*_k‖² ≥ (δ − μ²_{k,k−1}) ‖b*_{k−1}‖² for all k.
Then ‖b_1‖ ≤ (4/(4δ−1))^{(d−1)/2} λ_1, so b_1 is within an exponential factor of the shortest vector.

Three implementations:
  lll_exact    — textbook, every quantity a Fraction. The reference.
  lll_integer  — Cohen's integral LLL (Algorithm 2.6.7): the same arithmetic kept in integers
                 via d_i = Π‖b*_j‖² and λ_ij = d_j μ_ij. Exact and several times faster.
  lll          — Schnorr–Euchner style with floating-point Gram–Schmidt over an exact integer basis.
                 Fast; its output is always checkable by `is_lll_reduced`, which is exact.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np


def _dot(u, v) -> int:
    return sum(int(a) * int(b) for a, b in zip(u, v))


def gram_schmidt(B) -> tuple[list[list[Fraction]], list[Fraction]]:
    """Exact μ matrix and squared norms ‖b*_i‖² of the Gram–Schmidt vectors."""
    B = [[int(x) for x in row] for row in B]
    d = len(B)
    star: list[list[Fraction]] = []
    norms: list[Fraction] = []
    mu = [[Fraction(0)] * d for _ in range(d)]
    for i in range(d):
        v = [Fraction(x) for x in B[i]]
        for j in range(i):
            if norms[j] == 0:
                continue
            mu[i][j] = sum((Fraction(a) * b for a, b in zip(B[i], star[j])), Fraction(0)) / norms[j]
            v = [a - mu[i][j] * b for a, b in zip(v, star[j])]
        mu[i][i] = Fraction(1)
        star.append(v)
        norms.append(sum((a * a for a in v), Fraction(0)))
    return mu, norms


def is_lll_reduced(B, delta=Fraction(3, 4), detail: bool = False):
    """Exact check of both LLL conditions."""
    delta = Fraction(delta)
    mu, norms = gram_schmidt(B)
    d = len(norms)
    worst_mu = max((abs(mu[i][j]) for i in range(d) for j in range(i)), default=Fraction(0))
    size_ok = worst_mu <= Fraction(1, 2)
    slack = [norms[k] - (delta - mu[k][k - 1] ** 2) * norms[k - 1] for k in range(1, d)]
    lovasz_ok = all(s >= 0 for s in slack)
    if detail:
        return {"size_reduced": size_ok, "lovasz": lovasz_ok, "max_mu": float(worst_mu),
                "min_lovasz_slack": float(min(slack)) if slack else 0.0}
    return size_ok and lovasz_ok


def lll_exact(B, delta=Fraction(3, 4), trace=None) -> list[list[int]]:
    """Textbook LLL with rational Gram–Schmidt, updated after every step (recomputed on swaps).

    If `trace` is a list, each step is appended as (kind, k, basis) for animation."""
    delta = Fraction(delta)
    B = [[int(x) for x in row] for row in B]
    d = len(B)
    mu, norms = gram_schmidt(B)
    k = 1
    while k < d:
        for j in range(k - 1, -1, -1):
            r = round(mu[k][j])
            if r:
                B[k] = [a - r * b for a, b in zip(B[k], B[j])]
                for i in range(j + 1):
                    mu[k][i] -= r * mu[j][i]
                if trace is not None:
                    trace.append(("reduce", k, [row[:] for row in B]))
        if norms[k] >= (delta - mu[k][k - 1] ** 2) * norms[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            mu, norms = gram_schmidt(B)
            if trace is not None:
                trace.append(("swap", k, [row[:] for row in B]))
            k = max(k - 1, 1)
    return B


def lll_integer(B, delta=Fraction(3, 4)) -> list[list[int]]:
    """Cohen's integral LLL for a basis of independent rows. All arithmetic in Python integers."""
    delta = Fraction(delta)
    dn, dd = delta.numerator, delta.denominator
    b = [[int(x) for x in row] for row in B]
    n = len(b)
    if n == 0:
        return b
    D = [1] + [0] * n  # D[i+1] = d_i = Π_{j≤i} ‖b*_j‖²
    lam = [[0] * n for _ in range(n)]
    D[1] = _dot(b[0], b[0])
    kmax = 0
    k = 1

    def red(k, l):
        if 2 * abs(lam[k][l]) > D[l + 1]:
            # nearest integer to λ_kl / d_l, exact
            r = (2 * lam[k][l] + D[l + 1]) // (2 * D[l + 1])
            b[k] = [x - r * y for x, y in zip(b[k], b[l])]
            lam[k][l] -= r * D[l + 1]
            for i in range(l):
                lam[k][i] -= r * lam[l][i]

    def swap(k):
        b[k], b[k - 1] = b[k - 1], b[k]
        for j in range(k - 1):
            lam[k][j], lam[k - 1][j] = lam[k - 1][j], lam[k][j]
        l = lam[k][k - 1]
        B_ = (D[k - 1] * D[k + 1] + l * l) // D[k]
        for i in range(k + 1, kmax + 1):
            t = lam[i][k]
            lam[i][k] = (D[k + 1] * lam[i][k - 1] - l * t) // D[k]
            lam[i][k - 1] = (B_ * t + l * lam[i][k]) // D[k + 1]
        D[k] = B_

    while k < n:
        if k > kmax:
            kmax = k
            for j in range(k + 1):
                u = _dot(b[k], b[j])
                for i in range(j):
                    u = (D[i + 1] * u - lam[k][i] * lam[j][i]) // D[i]
                if j < k:
                    lam[k][j] = u
                else:
                    if u == 0:
                        raise ValueError("rows are linearly dependent")
                    D[k + 1] = u
        red(k, k - 1)
        # Lovász:  d_k d_{k-2} ≥ (δ d_{k-1}² − λ²)   in integers:  dd·d_k·d_{k-2} < dn·d_{k-1}² − dd·λ²  → swap
        if dd * D[k + 1] * D[k - 1] < dn * D[k] * D[k] - dd * lam[k][k - 1] ** 2:
            swap(k)
            k = max(1, k - 1)
        else:
            for l in range(k - 2, -1, -1):
                red(k, l)
            k += 1
    return b


def lll(B, delta: float = 0.99, max_loops: int = 10**7) -> np.ndarray:
    """Floating-point LLL on an exact integer basis (int64 or object rows), Schnorr–Euchner style.

    Gram–Schmidt is kept in float64 and recomputed for row k from the integer basis, so rounding never
    accumulates. Use `is_lll_reduced` to certify the output exactly."""
    B = np.array(B, dtype=np.int64)
    d = B.shape[0]
    Bf = B.astype(float)
    mu = np.zeros((d, d))
    bstar = np.zeros_like(Bf)
    norms = np.zeros(d)

    def gso_row(i):
        v = Bf[i].copy()
        if i:
            mu[i, :i] = (bstar[:i] @ Bf[i]) / norms[:i]
            v -= mu[i, :i] @ bstar[:i]
        bstar[i] = v
        norms[i] = v @ v

    gso_row(0)
    k = 1
    loops = 0
    while k < d:
        loops += 1
        if loops > max_loops:
            raise RuntimeError("LLL did not converge")
        gso_row(k)
        changed = False
        for j in range(k - 1, -1, -1):
            r = round(mu[k, j])
            if r:
                B[k] -= r * B[j]
                mu[k, :j] -= r * mu[j, :j]
                mu[k, j] -= r
                changed = True
        if changed:
            Bf[k] = B[k].astype(float)
            gso_row(k)
        if norms[k] >= (delta - mu[k, k - 1] ** 2) * norms[k - 1]:
            k += 1
        else:
            B[[k - 1, k]] = B[[k, k - 1]]
            Bf[[k - 1, k]] = Bf[[k, k - 1]]
            # rows below k−1 are untouched; row k−1 is recomputed at the top of the loop, except row 0
            if k == 1:
                gso_row(0)
            k = max(k - 1, 1)
    return B


def root_hermite_factor(B) -> float:
    """δ_0 with ‖b_1‖ = δ_0^d · det(L)^{1/d}: how far the first vector is from the Gaussian heuristic."""
    B = np.asarray(B, dtype=float)
    d = B.shape[0]
    G = B @ B.T
    sign, logdet = np.linalg.slogdet(G)
    log_vol = 0.5 * logdet
    b1 = np.linalg.norm(B[0])
    return float(math.exp((math.log(b1) - log_vol / d) / d))


def potential(B) -> float:
    """log₂ of Π ‖b*_i‖^{2(d−i)}: decreases by a factor < δ at every LLL swap (the termination proof)."""
    _, norms = gram_schmidt(B)
    d = len(norms)
    return sum((d - i) * math.log2(float(n)) for i, n in enumerate(norms) if n > 0)
