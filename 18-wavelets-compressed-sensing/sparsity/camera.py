"""A simulated single-pixel camera.

A single-pixel camera has one light sensor and a mirror array (a DMD) that shows a pattern. Each exposure records
one number, the total light passing the pattern: ⟨pattern, scene⟩. Patterns here are 2D Walsh–Hadamard
functions, outer products of rows of the Hadamard matrix, so every mirror is +1 or −1 (in hardware, two 0/1
exposures subtracted). The full set of N² patterns is orthogonal, so with all of them the scene comes back
exactly; the point is to take far fewer.

Which patterns to take is the design question:

  random      Scrambled: random pixel signs, then a uniformly random subset of patterns. This is the version the
              theory covers (incoherent with every wavelet), and works for any sparse image.
  multilevel  Unscrambled, all of the lowest-sequency patterns, then a random sample whose density falls off
              with sequency. Natural images put most of their energy at coarse scales, so sampling them densely
              is cheap insurance (Adcock, Hansen, Poon and Roman, 2017).
  lowpass     The m lowest-sequency patterns and nothing else, reconstructed linearly. No sparsity, no L1: the
              baseline compressed sensing has to beat.

Sequency (the number of sign changes in a Hadamard row) plays the part of frequency.
"""

from __future__ import annotations

from math import sqrt

import numpy as np

from .cs import Operator, fwht

STRATEGIES = ("random", "multilevel", "lowpass")


def sequency(n: int) -> np.ndarray:
    """Sign changes along each row of the natural-order n × n Hadamard matrix."""
    H = fwht(np.eye(n))
    return (np.diff(H, axis=1) != 0).sum(axis=1)


def walsh2(img: np.ndarray) -> np.ndarray:
    """Orthonormal 2D Walsh–Hadamard transform, H X H / N. H is symmetric and H² = N·I, so this is its own
    inverse."""
    n = img.shape[-1]
    return np.swapaxes(fwht(np.swapaxes(fwht(img), -1, -2)), -1, -2) / n


def sample_patterns(n: int, m: int, strategy: str, rng: np.random.Generator, dense_share: float = 0.5,
                    decay: float = 2.0) -> np.ndarray:
    """Indices (into the flattened N × N pattern grid) of the m patterns to show."""
    if not 1 <= m <= n * n:
        raise ValueError("the number of measurements must be between 1 and the number of pixels")
    s = sequency(n)
    radius = np.hypot(s[:, None], s[None, :]).ravel()
    order = np.argsort(radius, kind="stable")
    if strategy == "random":
        return np.sort(rng.choice(n * n, size=m, replace=False))
    if strategy == "lowpass":
        return np.sort(order[:m])
    if strategy == "multilevel":
        dense = int(dense_share * m)
        rest = order[dense:]
        weights = 1.0 / (1.0 + radius[rest]) ** decay
        picked = rng.choice(rest, size=m - dense, replace=False, p=weights / weights.sum())
        return np.sort(np.concatenate([order[:dense], picked]))
    raise ValueError(f"unknown strategy {strategy!r}; choose from {', '.join(STRATEGIES)}")


class SinglePixelCamera(Operator):
    """The measurement operator x ↦ (√(N²/m)) · (W D x)[chosen], with D the random pixel signs (all +1 unless
    scrambled). The scale gives every column unit norm, the convention used throughout; ‖A‖² = N²/m."""

    def __init__(self, n: int, m: int, strategy: str = "multilevel", seed: int = 0, **kw):
        rng = np.random.default_rng(seed)
        self.n, self.m, self.strategy = n, m, strategy
        self.shape = (m, n * n)
        self.signs = rng.choice([-1.0, 1.0], size=n * n) if strategy == "random" else np.ones(n * n)
        self.idx = sample_patterns(n, m, strategy, rng, **kw)
        self.scale = sqrt(n * n / m)

    def matvec(self, x):
        return walsh2((self.signs * x).reshape(self.n, self.n)).ravel()[self.idx] * self.scale

    def rmatvec(self, y):
        full = np.zeros(self.n * self.n)
        full[self.idx] = y
        return self.signs * walsh2(full.reshape(self.n, self.n)).ravel() * self.scale

    def norm_squared(self, iters: int = 0, seed: int = 0) -> float:
        return self.n * self.n / self.m

    def linear(self, y) -> np.ndarray:
        """The minimum-norm image consistent with the measurements (the rows are orthogonal, so A⁺ = Aᵀ m/N²):
        every pattern not taken is assumed to be zero."""
        return (self.rmatvec(y) / self.scale**2).reshape(self.n, self.n)

    def pattern(self, i: int) -> np.ndarray:
        """The ±1 mirror pattern of measurement i."""
        e = np.zeros(self.n * self.n)
        e[self.idx[i]] = 1.0
        return (self.signs * walsh2(e.reshape(self.n, self.n)).ravel() * self.n).reshape(self.n, self.n)

    def mask(self) -> np.ndarray:
        """Which patterns were taken, laid out by (row sequency, column sequency), for drawing."""
        s = sequency(self.n)
        inv = np.argsort(s)  # inv[q] = the Hadamard row with sequency q
        taken = np.zeros(self.n * self.n, dtype=bool)
        taken[self.idx] = True
        return taken.reshape(self.n, self.n)[np.ix_(inv, inv)]
