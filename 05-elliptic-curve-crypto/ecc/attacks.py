"""Breaking our own weak parameters.

Every generic attack on the discrete logarithm Q = kP needs about √n group operations, which is why
real curves use n ≈ 2²⁵⁶ (2¹²⁸ steps) and why a 40-bit toy curve falls in seconds. A reused ECDSA nonce
is worse: it gives the key away with two subtractions and a division, on any curve.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from math import isqrt

from .curve import Curve, Point, add, mul, neg
from .field import batch_inv, inv, is_probable_prime, random_prime, sqrt_mod


# ---------- building toy curves of a chosen size ----------

def random_point(C: Curve, rng: random.Random) -> tuple[int, int]:
    while True:
        x = rng.randrange(C.p)
        y = sqrt_mod(x * x * x + C.a * x + C.b, C.p)
        if y is not None:
            return x, (y if rng.random() < 0.5 else -y % C.p)


def _killing_multiples(C: Curve, P: Point, lo: int, hi: int) -> set[int]:
    """Every M in [lo, hi] with M·P = O, by baby-step giant-step over the interval."""
    m = isqrt(hi - lo) + 1
    baby: dict[int, list[int]] = {}
    J: Point = None
    for j in range(m):
        if J is not None:
            baby.setdefault(J[0], []).append(j)
        J = add(C, J, P)
    step = mul(C, m, P)
    T = mul(C, lo, P)
    found = set()
    for i in range(m + 1):
        base = lo + i * m
        if T is None:
            found.add(base)
        else:
            for j in baby.get(T[0], ()):
                # T = ±jP, so (base ∓ j)·P = O
                for M in (base - j, base + j):
                    if lo <= M <= hi and mul(C, M, P) is None:
                        found.add(M)
        T = add(C, T, step)
    return found


def curve_order(p: int, a: int, b: int, rng: random.Random, tries: int = 10) -> int | None:
    """#E(GF(p)) by the Shanks–Mestre method: Hasse says it lies within 2√p of p + 1, and the true order
    is the one multiple in that window that kills every point."""
    C = Curve("probe", p, a, b, G=(0, 0), n=0)
    lo, hi = p + 1 - 2 * isqrt(p) - 2, p + 1 + 2 * isqrt(p) + 2
    candidates: set[int] | None = None
    for _ in range(tries):
        found = _killing_multiples(C, random_point(C, rng), lo, hi)
        candidates = found if candidates is None else candidates & found
        if len(candidates) == 1:
            return next(iter(candidates))
    return None


def is_weak(p: int, n: int, max_degree: int = 20) -> str | None:
    """Special structure that beats √n: anomalous curves (Smart's attack) and small embedding degree (MOV)."""
    if n == p:
        return "anomalous"
    for k in range(1, max_degree + 1):
        if pow(p, k, n) == 1:
            return f"embedding degree {k}"
    return None


def toy_curve(bits: int, rng: random.Random) -> Curve:
    """A random curve over a `bits`-bit prime field whose group order is prime, so every point but O
    generates the whole group and the discrete log has no small factors to exploit (Pohlig–Hellman)."""
    while True:
        p = random_prime(bits, rng)
        for _ in range(64):
            a, b = rng.randrange(p), rng.randrange(p)
            if (4 * a**3 + 27 * b * b) % p == 0:
                continue  # singular: a cusp or node, not an elliptic curve
            n = curve_order(p, a, b, rng)
            if n is None or not is_probable_prime(n) or is_weak(p, n):
                continue
            G = random_point(Curve("probe", p, a, b, G=(0, 0), n=n), rng)
            return Curve(f"toy-{bits}", p, a, b, G=G, n=n)


# ---------- generic discrete-log attacks ----------

@dataclass
class Attack:
    k: int
    ops: int  # group operations
    seconds: float
    memory: int  # points stored


def bsgs(C: Curve, P: Point, Q: Point) -> Attack:
    """Baby-step giant-step: write k = i·m + j with m = ⌈√n⌉, tabulate jP, then step Q − i·mP until it
    lands in the table. √n time and √n memory; deterministic."""
    t0 = time.perf_counter()
    n = C.n
    m = isqrt(n - 1) + 1
    table: dict[int, int] = {}
    J: Point = None
    for j in range(m):
        if J is None:
            table.setdefault(None, j)
        else:
            table.setdefault(J[0], j)  # keyed by x alone: jP and −jP share it, halving memory
        J = add(C, J, P)
    giant = neg(C, mul(C, m, P))
    T = Q
    for i in range(m + 1):
        key = None if T is None else T[0]
        if key in table:
            j = table[key]
            for k in ((i * m + j) % n, (i * m - j) % n):
                if mul(C, k, P) == Q:
                    return Attack(k, m + i, time.perf_counter() - t0, len(table))
        T = add(C, T, giant)
    raise ValueError("Q is not a multiple of P")


def pollard_rho(C: Curve, P: Point, Q: Point, rng: random.Random, walkers: int = 16,
                partitions: int = 32) -> Attack:
    """Parallel Pollard rho with distinguished points (van Oorschot–Wiener).

    Each walker takes pseudo-random steps X ← X + R_j, where the step R_j = c_jP + d_jQ is chosen by the
    bits of X, and it tracks X = aP + bQ. Two walkers that ever land on the same point follow the same
    path from then on; the collision is noticed at the next "distinguished" point (low bits of x zero).
    Then aP + bQ = a'P + b'Q gives k = (a − a')/(b' − b). By the birthday bound that takes about
    √(πn/2) steps, with almost no memory. All walkers advance together so that one field inversion,
    shared by Montgomery's trick, serves the whole batch.
    """
    t0 = time.perf_counter()
    n, p = C.n, C.p
    dp_bits = max(1, n.bit_length() // 4 - 3)
    dp_mask = (1 << dp_bits) - 1
    max_trail = 40 << dp_bits
    steps = []
    for _ in range(partitions):
        c, d = rng.randrange(n), rng.randrange(n)
        steps.append((c, d, add(C, mul(C, c, P), mul(C, d, Q))))

    def fresh():
        while True:
            a, b = rng.randrange(n), rng.randrange(1, n)
            X = add(C, mul(C, a, P), mul(C, b, Q))
            if X is not None:
                return [X[0], X[1], a, b, 0]

    walks = [fresh() for _ in range(walkers)]
    seen: dict[tuple[int, int], tuple[int, int]] = {}
    ops = 0
    while True:
        chosen = [steps[(w[0] >> dp_bits) % partitions] for w in walks]
        dens = [(R[2][0] - w[0]) % p if R[2] is not None else 1 for w, R in zip(walks, chosen)]
        if 0 in dens:  # a walker sits on ±R_j: vanishingly rare, so just restart it
            i = dens.index(0)
            walks[i] = fresh()
            continue
        invs = batch_inv(dens, p)
        for w, (c, d, R), di in zip(walks, chosen, invs):
            x1, y1 = w[0], w[1]
            if R is None:
                continue
            lam = (R[1] - y1) * di % p
            x3 = (lam * lam - x1 - R[0]) % p
            w[0], w[1] = x3, (lam * (x1 - x3) - y1) % p
            w[2], w[3], w[4] = (w[2] + c) % n, (w[3] + d) % n, w[4] + 1
        ops += walkers
        for i, w in enumerate(walks):
            if w[0] & dp_mask == 0:
                # Keep walking past a distinguished point: restarting would cost two scalar multiplications.
                key = (w[0], w[1])
                if key in seen:
                    a0, b0 = seen[key]
                    if (w[3] - b0) % n:
                        k = (a0 - w[2]) * inv(w[3] - b0, n) % n
                        if mul(C, k, P) == Q:
                            return Attack(k, ops, time.perf_counter() - t0, len(seen))
                    walks[i] = fresh()  # same coefficients: this walker has come round its own cycle
                else:
                    seen[key] = (w[2], w[3])
                    w[4] = 0
            elif w[4] > max_trail:  # trapped in a cycle with no distinguished point on it
                walks[i] = fresh()


# ---------- nonce reuse ----------

def recover_from_reused_nonce(n: int, z1: int, sig1: tuple[int, int], z2: int, sig2: tuple[int, int]):
    """Two ECDSA signatures that share k share r, and then
        s₁ − s₂ = k⁻¹(z₁ − z₂)  ⇒  k = (z₁ − z₂)/(s₁ − s₂),   and   d = (s₁k − z₁)/r   (all mod n).
    """
    (r1, s1), (r2, s2) = sig1, sig2
    if r1 != r2:
        raise ValueError("different r: these signatures used different nonces")
    k = (z1 - z2) * inv(s1 - s2, n) % n
    d = (s1 * k - z1) * inv(r1, n) % n
    return d, k
