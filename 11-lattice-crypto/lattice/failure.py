"""Kyber's decryption-failure probability, computed exactly from the noise distributions.

Decryption reads w = v − sᵀu. Expanding the definitions,
    w − ⌊q/2⌉·m = eᵀy + e2 + Δv − sᵀ(e1 + Δu),
where Δu, Δv are the rounding errors from compressing u to d_u bits and v to d_v bits. Each coefficient of eᵀy
is a sum of k·n products of two centred-binomial coefficients (the negacyclic signs don't change the law, since
the binomial distribution is symmetric), and likewise for sᵀ(e1 + Δu). Treating the terms as independent, as the
Kyber designers' script does, the law of one coefficient is a chain of exact convolutions. A message bit is
wrong when that coefficient leaves (−q/4, q/4), and a union bound over the n coefficients gives the per-message
failure probability.
"""

from __future__ import annotations

import math

import numpy as np

from . import kyber


class Law:
    """A probability mass function on a contiguous range of integers, stored as (offset, array)."""

    def __init__(self, lo: int, p):
        self.lo = int(lo)
        self.p = np.asarray(p, dtype=float)

    @property
    def support(self) -> np.ndarray:
        return np.arange(self.lo, self.lo + len(self.p))

    def __add__(self, other: "Law") -> "Law":
        return Law(self.lo + other.lo, np.convolve(self.p, other.p))

    def times(self, other: "Law") -> "Law":
        """Law of X·Y for independent X, Y."""
        xs, ys = self.support, other.support
        prod = np.multiply.outer(xs, ys).ravel()
        w = np.multiply.outer(self.p, other.p).ravel()
        lo, hi = prod.min(), prod.max()
        out = np.zeros(hi - lo + 1)
        np.add.at(out, prod - lo, w)
        return Law(lo, out)

    def power(self, count: int) -> "Law":
        """Law of the sum of `count` independent copies, by repeated squaring."""
        result = Law(0, [1.0])
        base = self
        while count:
            if count & 1:
                result = result + base
            count >>= 1
            if count:
                base = base + base
        return result

    def tail(self, t: float) -> float:
        """P(|X| > t)."""
        xs = self.support
        return float(self.p[np.abs(xs) > t].sum())

    def variance(self) -> float:
        xs = self.support.astype(float)
        mean = (self.p * xs).sum()
        return float((self.p * (xs - mean) ** 2).sum())


def binomial(eta: int) -> Law:
    xs = np.arange(-eta, eta + 1)
    p = np.array([math.comb(2 * eta, eta + x) for x in xs], dtype=float) / 4**eta
    return Law(-eta, p)


def rounding(d: int, q: int = kyber.Q) -> Law:
    """Law of Decompress_d(Compress_d(x)) − x (centred mod q) for x uniform in Z_q."""
    x = np.arange(q)
    err = (kyber.decompress(kyber.compress(x, d), d) - x) % q
    err = np.where(err > q // 2, err - q, err)
    lo, hi = err.min(), err.max()
    out = np.bincount(err - lo, minlength=hi - lo + 1).astype(float) / q
    return Law(lo, out)


def coefficient_law(p: kyber.Params) -> Law:
    n, k = kyber.N, p.k
    s = binomial(p.eta1)  # s, e and y all use η1
    e1_du = binomial(p.eta2) + rounding(p.du)
    e2_dv = binomial(p.eta2) + rounding(p.dv)
    first = s.times(s).power(k * n)  # eᵀy
    second = s.times(e1_du).power(k * n)  # sᵀ(e1 + Δu)
    return first + second + e2_dv


def failure_probability(p: kyber.Params) -> dict:
    law = coefficient_law(p)
    per_coeff = law.tail(kyber.Q / 4)
    total = min(1.0, kyber.N * per_coeff)
    return {"set": p.name, "per_coefficient": per_coeff, "per_message": total,
            "log2": math.log2(total) if total > 0 else float("-inf"), "std": math.sqrt(law.variance())}
