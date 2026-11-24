"""Recovering an LWE secret by lattice reduction: Kannan's embedding.

Given A (m×n) and b = A s + e mod q, the vectors A s mod q form the q-ary lattice
    Λ = { A z + q y : z ∈ Z^n, y ∈ Z^m }  ⊂ Z^m,  of determinant q^{m−n}.
b sits at distance ‖e‖ from the lattice point A s. Embedding the instance as one more row,

          ⎡ basis of Λ   0 ⎤
    B  =  ⎣ bᵀ            M ⎦  ,

makes (e, M) = (b, M) − (A s, 0) a lattice vector. When it is much shorter than every other vector (the
unique-SVP regime), LLL puts ±(e, M) in the reduced basis. Reading off e gives s by linear algebra mod q.

The basis of Λ is written in Hermite normal form: if the top n×n block A₁ is invertible mod q,
Λ = row span of [ I_n | (A₂A₁⁻¹)ᵀ ] together with q·e_j for the last m−n coordinates.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .lll import lll
from .zq import DiscreteGaussian, centered, mat_inv_mod


def qary_basis(A, q: int) -> np.ndarray:
    """Rows spanning Λ_q(A) = { A z mod q }, as an m×m upper-triangular HNF-style basis."""
    A = np.asarray(A, dtype=np.int64) % q
    m, n = A.shape
    A1inv = mat_inv_mod(A[:n], q)
    C = (A[n:] @ A1inv) % q  # (m−n)×n, so A A1⁻¹ = [I; C]
    B = np.zeros((m, m), dtype=np.int64)
    B[:n, :n] = np.eye(n, dtype=np.int64)
    B[:n, n:] = C.T
    B[n:, n:] = q * np.eye(m - n, dtype=np.int64)
    return B


def embedding_basis(A, b, q: int, M: int = 1) -> np.ndarray:
    m = len(b)
    L = qary_basis(A, q)
    E = np.zeros((m + 1, m + 1), dtype=np.int64)
    E[:m, :m] = L
    E[m, :m] = np.asarray(b, dtype=np.int64) % q
    E[m, m] = M
    return E


def recover(A, b, q: int, M: int = 1, delta: float = 0.99) -> dict:
    """Run the attack. Returns the recovered secret (or None) and what the reduction found."""
    A = np.asarray(A, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    m, n = A.shape
    t0 = time.perf_counter()
    R = lll(embedding_basis(A, b, q, M), delta)
    seconds = time.perf_counter() - t0
    A1inv = mat_inv_mod(A[:n], q)
    for row in R:
        if abs(int(row[-1])) != M:
            continue
        # (b, M) − (A s, 0) = (e, M); the reduced basis may hold it with either sign
        e = row[:-1] * int(np.sign(row[-1]))
        s = (A1inv @ ((b[:n] - e[:n]) % q)) % q
        resid = centered(b - A @ s, q)
        if np.array_equal(resid, e) or np.abs(resid).max() <= np.abs(e).max():
            return {"secret": s, "error": resid, "seconds": seconds, "dimension": m + 1,
                    "first_norm": float(np.linalg.norm(R[0])), "found_norm": float(np.linalg.norm(row))}
    return {"secret": None, "seconds": seconds, "dimension": m + 1,
            "first_norm": float(np.linalg.norm(R[0])), "found_norm": None}


def instance(n: int, m: int, q: int, sigma: float, rng: np.random.Generator):
    """A fresh LWE instance whose top n×n block is invertible mod q (redraw otherwise)."""
    g = DiscreteGaussian(sigma)
    while True:
        A = rng.integers(0, q, size=(m, n), dtype=np.int64)
        try:
            mat_inv_mod(A[:n], q)
            break
        except ValueError:
            continue
    s = rng.integers(0, q, size=n, dtype=np.int64)
    e = g.sample(m, rng)
    return A, (A @ s + e) % q, s, e


def predicted_success(n: int, m: int, q: int, sigma: float, delta0: float = 1.0219, tau: float = 0.4) -> bool:
    """Gama–Nguyen style estimate: unique-SVP is solved when λ₂/λ₁ > τ·δ₀^d.

    λ₁ ≈ σ√(m+1) (the planted vector) and λ₂ ≈ the Gaussian heuristic √(d/(2πe))·det^{1/d}."""
    d = m + 1
    log_det = (m - n) * math.log(q)
    gh = math.sqrt(d / (2 * math.pi * math.e)) * math.exp(log_det / d)
    lam1 = sigma * math.sqrt(m + 1)
    return gh / lam1 > tau * delta0**d


def gap(n: int, m: int, q: int, sigma: float) -> float:
    d = m + 1
    gh = math.sqrt(d / (2 * math.pi * math.e)) * math.exp((m - n) * math.log(q) / d)
    return gh / (sigma * math.sqrt(m + 1))


def best_m(n: int, q: int, sigma: float, m_max: int, delta0: float = 1.0219) -> int:
    """Number of samples maximising gap/δ₀^d (using every sample is not optimal)."""
    best, arg = -1e9, n + 1
    for m in range(n + 1, m_max + 1):
        v = math.log(gap(n, m, q, sigma)) - (m + 1) * math.log(delta0)
        if v > best:
            best, arg = v, m
    return arg


def delta_bkz(beta: int) -> float:
    """Root Hermite factor reached by BKZ with block size β (Chen–Nguyen asymptotic, good for β ≥ 50)."""
    return ((beta / (2 * math.pi * math.e)) * (math.pi * beta) ** (1 / beta)) ** (1 / (2 * (beta - 1)))


def core_svp(n: int, q: int, sigma: float, samples: int, small_secret: bool = True, m_step: int = 4) -> dict:
    """Smallest BKZ block size β for which the primal (uSVP) attack succeeds, by the ADPS16 criterion:

        σ·√β ≤ δ(β)^{2β−d} · Vol(L)^{1/d}

    i.e. the projection of the planted short vector onto the last β Gram–Schmidt directions is shorter than the
    β-th Gram–Schmidt norm of a BKZ-β reduced basis (geometric series assumption). With a short secret
    (Bai–Galbraith), the lattice has d = m + n + 1 and volume q^m; with a uniform secret (Kannan, as attacked
    in this project), d = m + 1 and volume q^{m−n}. Cost is quoted as 2^{0.292β} (classical sieving)."""
    best = None
    lo_m = 1 if small_secret else n + 1
    for m in range(lo_m, samples + 1, m_step):
        d = m + n + 1 if small_secret else m + 1
        log_vol = (m if small_secret else m - n) * math.log(q)
        for beta in range(50, d):
            if math.log(sigma) + 0.5 * math.log(beta) <= (2 * beta - d) * math.log(delta_bkz(beta)) + log_vol / d:
                if best is None or beta < best["beta"]:
                    best = {"beta": beta, "m": m, "d": d}
                break
    if best:
        best["log2_cost"] = 0.292 * best["beta"]
    return best or {"beta": None, "m": None, "d": None, "log2_cost": None}
