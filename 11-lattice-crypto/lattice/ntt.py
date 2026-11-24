"""Polynomial rings Z_q[x]/(xⁿ + 1) and the number-theoretic transform.

When q ≡ 1 (mod 2n) there is a primitive 2n-th root of unity ψ mod q, and xⁿ + 1 = Π (x − ψ^{2i+1}). Evaluating
at those n roots is a ring isomorphism to Z_q^n with pointwise multiplication (Chinese remainder theorem), so a
product costs two forward transforms, n multiplications and one inverse transform: O(n log n) instead of O(n²).
The transform is the FFT's butterfly network over Z_q: Cooley–Tukey forward, Gentleman–Sande inverse.

Ring-LWE (Lyubashevsky, Peikert and Regev 2010) replaces the m×n matrix A with one polynomial a, so keys and
ciphertexts shrink by a factor of n and every product is an NTT.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def bitrev(x: int, bits: int) -> int:
    return int(format(x, f"0{bits}b")[::-1], 2)


def find_root(q: int, order: int) -> int:
    """Smallest primitive `order`-th root of unity mod prime q."""
    if (q - 1) % order:
        raise ValueError(f"{order} does not divide q − 1")
    for g in range(2, q):
        w = pow(g, (q - 1) // order, q)
        if pow(w, order // 2, q) != 1:
            return w
    raise ValueError("no root found")


def schoolbook(a, b, q: int) -> np.ndarray:
    """Negacyclic product by definition: multiply out, then fold xⁿ = −1. The O(n²) reference."""
    a = np.asarray(a, dtype=np.int64) % q
    b = np.asarray(b, dtype=np.int64) % q
    n = len(a)
    full = np.convolve(a, b)  # entries < n·q², fine in int64 for q < 2^25
    full = np.concatenate([full, [0]])
    return (full[:n] - full[n:]) % q


class NTT:
    """Negacyclic NTT of length n over Z_q (q ≡ 1 mod 2n), in place, bit-reversed output order."""

    def __init__(self, n: int, q: int):
        self.n, self.q = n, q
        self.bits = n.bit_length() - 1
        self.psi = find_root(q, 2 * n)
        self.zetas = [pow(self.psi, bitrev(i, self.bits), q) for i in range(n)]
        self.zetas_inv = [pow(z, -1, q) for z in self.zetas]
        self.n_inv = pow(n, -1, q)

    def forward(self, a) -> np.ndarray:
        f = np.asarray(a, dtype=np.int64) % self.q
        q, n = self.q, self.n
        k = 1
        length = n // 2
        while length >= 1:
            # vectorised over every butterfly of this layer
            blocks = n // (2 * length)
            z = np.array(self.zetas[k : k + blocks], dtype=np.int64)
            f = f.reshape(blocks, 2, length)
            t = (z[:, None] * f[:, 1]) % q
            f = np.stack([(f[:, 0] + t) % q, (f[:, 0] - t) % q], axis=1).reshape(n)
            k += blocks
            length //= 2
        return f

    def inverse(self, f) -> np.ndarray:
        """Undo each Cooley–Tukey layer in reverse: (a + zb, a − zb) → (2a, 2zb), then divide by n at the end."""
        f = np.asarray(f, dtype=np.int64) % self.q
        q, n = self.q, self.n
        layers = []
        k, length = 1, n // 2
        while length >= 1:
            layers.append((k, length))
            k += n // (2 * length)
            length //= 2
        for k, length in reversed(layers):
            blocks = n // (2 * length)
            zi = np.array(self.zetas_inv[k : k + blocks], dtype=np.int64)
            f = f.reshape(blocks, 2, length)
            a, b = f[:, 0], f[:, 1]
            f = np.stack([(a + b) % q, (zi[:, None] * ((a - b) % q)) % q], axis=1).reshape(n)
        return f * self.n_inv % q

    def multiply(self, a, b) -> np.ndarray:
        return self.inverse(self.forward(a) * self.forward(b) % self.q)


@dataclass
class RingParams:
    n: int = 256
    q: int = 7681
    eta: int = 4  # errors from the centred binomial distribution on [−η, η]


def cbd(eta: int, size, rng: np.random.Generator) -> np.ndarray:
    """Centred binomial: (sum of η coin flips) − (sum of η coin flips). Variance η/2; no tables, constant time."""
    bits = rng.integers(0, 2, size=(2, eta) + tuple(np.atleast_1d(size)), dtype=np.int64)
    return bits[0].sum(axis=0) - bits[1].sum(axis=0)


class RingLWE:
    """LPR encryption of an n-bit message (Lyubashevsky–Peikert–Regev).

    keygen:  a uniform, s, e small;  public b = a·s + e.
    encrypt: r, e1, e2 small;  u = a·r + e1,  v = b·r + e2 + ⌊q/2⌋·m.
    decrypt: v − u·s = e·r − s·e1 + e2 + ⌊q/2⌋·m, and each coefficient is rounded to 0 or ⌊q/2⌋.
    """

    def __init__(self, p: RingParams = RingParams()):
        self.p = p
        self.ntt = NTT(p.n, p.q)

    def keygen(self, rng):
        p = self.p
        a = rng.integers(0, p.q, p.n, dtype=np.int64)
        s, e = cbd(p.eta, p.n, rng), cbd(p.eta, p.n, rng)
        b = (self.ntt.multiply(a, s) + e) % p.q
        return (a, b), s

    def encrypt(self, pk, bits, rng):
        p = self.p
        a, b = pk
        r, e1, e2 = (cbd(p.eta, p.n, rng) for _ in range(3))
        u = (self.ntt.multiply(a, r) + e1) % p.q
        v = (self.ntt.multiply(b, r) + e2 + (p.q // 2) * np.asarray(bits, dtype=np.int64)) % p.q
        return u, v

    def noisy(self, s, c) -> np.ndarray:
        u, v = c
        return (v - self.ntt.multiply(u, s)) % self.p.q

    def decrypt(self, s, c) -> np.ndarray:
        d = self.noisy(s, c)
        q = self.p.q
        return ((4 * d > q) & (4 * d < 3 * q)).astype(np.int64)
