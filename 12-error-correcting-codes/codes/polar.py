"""Polar codes with successive-cancellation decoding (Arıkan, 2009).

Combine two copies of a channel W with the butterfly (u₁, u₂) → (u₁ ⊕ u₂, u₂). Decoding u₁ first, while u₂
is unknown, sees a worse channel; decoding u₂ afterwards, knowing u₁, sees a better one. Repeating the
step n times turns N = 2ⁿ uses of W into N synthetic channels whose qualities polarise: almost all become
either nearly perfect or nearly useless, and the fraction of perfect ones tends to the capacity of W.
The code sends data on the K best and freezes the rest to zero. It was the first construction proven to
reach capacity on symmetric channels with an efficient decoder, and it carries control data in 5G.

Channel quality is tracked with Bhattacharyya parameters: a channel with parameter z splits into
2z − z² (worse) and z² (better). Successive cancellation walks the same tree: the f step gives the LLR of
the XOR of two halves, the g step the LLR of the second half once the first is decided.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Polar:
    N: int
    K: int
    frozen: np.ndarray  # bool, length N, True where the bit is fixed to zero
    reliability: np.ndarray  # Bhattacharyya parameter per synthetic channel (lower is better)

    @property
    def rate(self) -> float:
        return self.K / self.N


def bhattacharyya(N: int, design_snr_db: float, rate: float) -> np.ndarray:
    """Per-synthetic-channel Bhattacharyya bounds for BPSK on AWGN at the design Eb/N0, in log space so the
    tiny values of the best channels don't underflow."""
    es_n0 = rate * 10 ** (design_snr_db / 10)
    logz = np.array([-es_n0])  # z = exp(−Es/N0) for BPSK on AWGN
    while len(logz) < N:
        # log(2z − z²) = log z + log(2 − z); log z² = 2 log z. Interleave worse, better per parent.
        worse = logz + np.log(2 - np.exp(logz))
        better = 2 * logz
        logz = np.stack([worse, better], 1).ravel()
    return logz


def make(N: int = 1024, K: int = 512, design_snr_db: float = 2.0) -> Polar:
    if N & (N - 1):
        raise ValueError("N must be a power of two")
    logz = bhattacharyya(N, design_snr_db, K / N)
    frozen = np.ones(N, bool)
    frozen[np.argsort(logz)[:K]] = False
    return Polar(N, K, frozen, logz)


def transform(u: np.ndarray) -> np.ndarray:
    """x = u·F^{⊗n} with F = [[1, 0], [1, 1]], over the last axis, in the decoder's natural order."""
    x = u.copy()
    N = x.shape[-1]
    half = 1
    while half < N:
        x = x.reshape(*x.shape[:-1], N // (2 * half), 2, half)
        x[..., 0, :] ^= x[..., 1, :]
        x = x.reshape(*x.shape[:-3], N)
        half *= 2
    return x


def encode(code: Polar, message: np.ndarray) -> np.ndarray:
    """message: (frames, K) bits → (frames, N) codewords."""
    u = np.zeros((message.shape[0], code.N), np.uint8)
    u[:, ~code.frozen] = message
    return transform(u)


def _f(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """LLR of a ⊕ b: 2·atanh(tanh(a/2)·tanh(b/2)), written as the min-sum value plus its exact correction
    so it stays finite when both inputs are confident. (Plain min-sum costs about 0.2 dB at high SNR.)"""
    return (np.sign(a) * np.sign(b) * np.minimum(np.abs(a), np.abs(b))
            + np.logaddexp(0, -np.abs(a + b)) - np.logaddexp(0, -np.abs(a - b)))


def _g(a: np.ndarray, b: np.ndarray, left: np.ndarray) -> np.ndarray:
    """LLR of the second half once the XOR of the halves (left) is known."""
    return b + (1 - 2 * left.astype(np.float64)) * a


def decode(code: Polar, llr: np.ndarray) -> np.ndarray:
    """Successive cancellation for a batch. llr: (frames, N). Returns the decoded message bits (frames, K)."""
    llr = np.atleast_2d(llr).astype(np.float64)
    u, _ = _sc(llr, code.frozen)
    return u[:, ~code.frozen]


def _sc(llr: np.ndarray, frozen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (decided u bits, re-encoded x bits) for this subtree."""
    n = llr.shape[1]
    if n == 1:
        u = np.zeros_like(llr, dtype=np.uint8) if frozen[0] else (llr < 0).astype(np.uint8)
        return u, u
    if frozen.all():  # whole subtree frozen: nothing to decide
        z = np.zeros_like(llr, dtype=np.uint8)
        return z, z
    h = n // 2
    a, b = llr[:, :h], llr[:, h:]
    u_left, x_left = _sc(_f(a, b), frozen[:h])
    u_right, x_right = _sc(_g(a, b, x_left), frozen[h:])
    return np.concatenate([u_left, u_right], 1), np.concatenate([x_left ^ x_right, x_right], 1)
