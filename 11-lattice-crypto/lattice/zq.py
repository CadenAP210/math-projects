"""Arithmetic over Z_q and the noise distributions LWE needs."""

from __future__ import annotations

import math

import numpy as np


def centered(x, q: int):
    """Representative of x mod q in (-q/2, q/2]."""
    r = np.mod(x, q)
    return np.where(r > q // 2, r - q, r)


def inverse_mod(a: int, q: int) -> int:
    return pow(int(a) % q, -1, q)


def mat_inv_mod(A, q: int) -> np.ndarray:
    """Inverse of a square integer matrix modulo a prime q, by Gauss–Jordan elimination.

    Raises ValueError when the matrix is singular mod q."""
    A = np.array(A, dtype=np.int64) % q
    n = A.shape[0]
    M = np.concatenate([A, np.eye(n, dtype=np.int64)], axis=1)
    for col in range(n):
        pivots = np.nonzero(M[col:, col])[0]
        if len(pivots) == 0:
            raise ValueError("matrix is singular mod q")
        p = col + pivots[0]
        if p != col:
            M[[col, p]] = M[[p, col]]
        M[col] = M[col] * inverse_mod(M[col, col], q) % q
        factors = M[:, col].copy()
        factors[col] = 0
        M = (M - np.outer(factors, M[col])) % q
    return M[:, n:]


def solve_mod(A, b, q: int) -> np.ndarray:
    return mat_inv_mod(A, q) @ (np.asarray(b, dtype=np.int64) % q) % q


class DiscreteGaussian:
    """D_{Z,σ}: P(x) ∝ exp(-x²/(2σ²)) on the integers, tail-cut at ±τσ.

    Sampling inverts a cumulative table, so it is exact up to the tail cut (mass beyond 12σ is below 1e-31)."""

    def __init__(self, sigma: float, tail: float = 12.0):
        self.sigma = float(sigma)
        self.bound = max(1, int(math.ceil(tail * self.sigma)))
        self.support = np.arange(-self.bound, self.bound + 1)
        w = np.exp(-(self.support.astype(float) ** 2) / (2 * self.sigma**2))
        self.pmf = w / w.sum()
        self.cdf = np.cumsum(self.pmf)
        self.cdf[-1] = 1.0

    def sample(self, size, rng: np.random.Generator) -> np.ndarray:
        u = rng.random(size)
        return self.support[np.searchsorted(self.cdf, u, side="right").clip(0, len(self.support) - 1)]

    @property
    def variance(self) -> float:
        return float((self.pmf * self.support.astype(float) ** 2).sum())


def uniform(shape, q: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, q, size=shape, dtype=np.int64)
