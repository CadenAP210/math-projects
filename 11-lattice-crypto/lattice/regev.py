"""Regev's public-key encryption of single bits from learning with errors.

Key generation: secret s ∈ Z_q^n, public key (A, b = A s + e mod q) with A uniform m×n and e discrete Gaussian.
Encrypt bit μ: pick a random subset of the m rows (r ∈ {0,1}^m) and send u = rᵀA, v = rᵀb + μ·⌊q/2⌋.
Decrypt: v − ⟨u, s⟩ = rᵀe + μ·⌊q/2⌋. Read 1 when that lands in the half of the circle around q/2.

Correctness: the bit comes back right exactly when the accumulated error x = rᵀe stays inside the decision
window, which is |x| < q/4 up to half a unit (see `window`). If every |e_i| ≤ B, then |x| ≤ m·B, so m·B < q/4 − 1/2
guarantees correct decryption. With Gaussian errors the failure probability is computed exactly by `failure_rate`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .zq import DiscreteGaussian, centered


@dataclass
class Params:
    n: int = 64
    m: int = 256
    q: int = 3329
    sigma: float = 3.0

    @property
    def half(self) -> int:
        return self.q // 2


@dataclass
class PublicKey:
    A: np.ndarray
    b: np.ndarray
    params: Params


@dataclass
class SecretKey:
    s: np.ndarray
    e: np.ndarray
    params: Params


def keygen(p: Params, rng: np.random.Generator) -> tuple[PublicKey, SecretKey]:
    A = rng.integers(0, p.q, size=(p.m, p.n), dtype=np.int64)
    s = rng.integers(0, p.q, size=p.n, dtype=np.int64)
    e = DiscreteGaussian(p.sigma).sample(p.m, rng)
    b = (A @ s + e) % p.q
    return PublicKey(A, b, p), SecretKey(s, e, p)


def encrypt_bits(pk: PublicKey, bits, rng: np.random.Generator):
    """Encrypt many bits at once; returns (U, v) with one row of U per bit."""
    p = pk.params
    bits = np.asarray(bits, dtype=np.int64)
    R = rng.integers(0, 2, size=(len(bits), p.m), dtype=np.int64)
    U = (R @ pk.A) % p.q
    v = (R @ pk.b + bits * p.half) % p.q
    return U, v, R


def phase(sk: SecretKey, U, v) -> np.ndarray:
    """v − ⟨u, s⟩ mod q: the point on the circle that decryption reads."""
    p = sk.params
    return (np.asarray(v) - np.asarray(U) @ sk.s) % p.q


def decrypt_bits(sk: SecretKey, U, v) -> np.ndarray:
    d = phase(sk, U, v)
    q = sk.params.q
    return ((4 * d > q) & (4 * d < 3 * q)).astype(np.int64)


def window(q: int) -> tuple[int, int]:
    """Inclusive range of integer errors x that decrypt correctly for both bits.

    Bit 0 needs q/4 > |x| (read as 0); bit 1 needs q/4 < x + ⌊q/2⌋ < 3q/4."""
    xs = np.arange(-q // 2, q // 2 + 1)
    ok = correct_for(xs, 0, q) & correct_for(xs, 1, q)
    good = xs[ok]
    return int(good.min()), int(good.max())


def correct_for(x, bit: int, q: int) -> np.ndarray:
    d = (np.asarray(x) + bit * (q // 2)) % q
    got = (4 * d > q) & (4 * d < 3 * q)
    return got == bool(bit)


def worst_case_bound(p: Params, tail: float = 12.0) -> dict:
    """Deterministic guarantee: errors are cut at B = ⌈τσ⌉, so |rᵀe| ≤ m·B."""
    B = int(math.ceil(tail * p.sigma))
    lo, hi = window(p.q)
    return {"B": B, "max_error": p.m * B, "limit": min(-lo, hi), "guaranteed": p.m * B <= min(-lo, hi)}


def max_sigma_guaranteed(m: int, q: int, tail: float = 12.0) -> float:
    """Largest σ whose tail cut B = ⌈τσ⌉ still satisfies m·B inside the decryption window."""
    lo, hi = window(q)
    B = min(-lo, hi) // m
    return (B - 1e-9) / tail


def failure_rate(p: Params, bit: int | None = None) -> float:
    """Exact probability (over keys, messages and coins) that a bit decrypts wrongly.

    x = Σ_{i∈S} e_i with |S| ~ Binomial(m, 1/2) and the e_i i.i.d. discrete Gaussian, so the law of x given
    |S| = k is the k-fold convolution of the error pmf. Averaging the two bits gives the rate for a random bit."""
    g = DiscreteGaussian(p.sigma)
    pmf = g.pmf
    off = g.bound
    k_probs = np.array([math.comb(p.m, k) for k in range(p.m + 1)], dtype=float) / 2.0**p.m
    bits = [0, 1] if bit is None else [bit]
    total = 0.0
    law = np.array([1.0])  # law of the sum of k errors, support from -k·off
    for k in range(p.m + 1):
        if k > 0:
            law = np.convolve(law, pmf)
            law[law < 1e-300] = 0.0
        if k_probs[k] < 1e-300:
            continue
        xs = np.arange(len(law)) - k * off
        fail = 0.0
        for b in bits:
            fail += law[~correct_for(xs, b, p.q)].sum()
        total += k_probs[k] * fail / len(bits)
    return float(total)


def tail_bound(p: Params) -> float:
    """A guaranteed upper bound on the failure rate, valid for every σ.

    A centred discrete Gaussian is σ-subgaussian: E[exp(tX)] ≤ exp(σ²t²/2) (Micciancio–Peikert 2012, Lemma 2.8).
    A sum of k of them is √k·σ-subgaussian, so Chernoff gives P(|x| ≥ t) ≤ 2·exp(−t²/(2kσ²)). Decryption can
    only fail once |x| reaches t = min(−lo, hi) + 1, the first value outside the window. Average over k ~ Bin(m, ½)."""
    lo, hi = window(p.q)
    t = min(-lo, hi) + 1
    tot = 0.0
    for k in range(1, p.m + 1):
        w = math.comb(p.m, k) / 2.0**p.m
        tot += w * min(1.0, 2 * math.exp(-(t * t) / (2 * k * p.sigma**2)))
    return tot


def failure_rate_normal(p: Params) -> float:
    """The same probability with x treated as Gaussian: x | k ~ N(0, kσ²), failure when |x| ≥ q/4."""
    tot = 0.0
    for k in range(1, p.m + 1):
        w = math.comb(p.m, k) / 2.0**p.m
        sd = math.sqrt(k) * p.sigma
        tot += w * math.erfc((p.q / 4) / (sd * math.sqrt(2)))
    return tot


def simulate(p: Params, keys: int, bits_per_key: int, rng: np.random.Generator) -> dict:
    """Measured failure rate: encrypt random bits under fresh keys and count wrong decryptions.

    Failures cluster by key (a key with a large e fails more often), so the standard error is taken from the
    spread of the per-key rates rather than from a binomial count."""
    per_key = np.zeros(keys)
    for i in range(keys):
        pk, sk = keygen(p, rng)
        bits = rng.integers(0, 2, size=bits_per_key)
        U, v, _ = encrypt_bits(pk, bits, rng)
        per_key[i] = (decrypt_bits(sk, U, v) != bits).mean()
    rate = float(per_key.mean())
    return {"wrong": int(round(per_key.sum() * bits_per_key)), "total": keys * bits_per_key, "rate": rate,
            "stderr": float(per_key.std(ddof=1) / math.sqrt(keys)) if keys > 1 else float("nan")}


def text_to_bits(text: str) -> np.ndarray:
    data = text.encode("utf-8")
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little").astype(np.int64)


def bits_to_text(bits) -> str:
    b = np.packbits(np.asarray(bits, dtype=np.uint8), bitorder="little").tobytes()
    return b.decode("utf-8", errors="replace")


def errors_of(sk: SecretKey, U, v, bits) -> np.ndarray:
    """The accumulated error rᵀe for each ciphertext, read back from the phase."""
    q = sk.params.q
    return centered(phase(sk, U, v) - np.asarray(bits) * (q // 2), q)
