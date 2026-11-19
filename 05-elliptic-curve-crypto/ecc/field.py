"""Arithmetic in the prime field GF(p): inverses, square roots and primality.

Python's integers are arbitrary precision, so the only work here is the number theory itself.
"""

from __future__ import annotations

import random


def egcd(a: int, b: int) -> tuple[int, int, int]:
    """Return (g, x, y) with a·x + b·y = g = gcd(a, b), iteratively so deep inputs can't overflow the stack."""
    x0, x1, y0, y1 = 1, 0, 0, 1
    while b:
        q, a, b = a // b, b, a % b
        x0, x1 = x1, x0 - q * x1
        y0, y1 = y1, y0 - q * y1
    return a, x0, y0


def inv(a: int, p: int) -> int:
    """The inverse of a modulo p, from the Bézout identity a·x + p·y = 1."""
    g, x, _ = egcd(a % p, p)
    if g != 1:
        raise ZeroDivisionError(f"{a} has no inverse modulo {p}")
    return x % p


def batch_inv(values: list[int], p: int) -> list[int]:
    """Montgomery's trick: invert many elements with one inversion and 3(n − 1) multiplications."""
    prefix = [1] * (len(values) + 1)
    for i, v in enumerate(values):
        prefix[i + 1] = prefix[i] * v % p
    running = inv(prefix[-1], p)
    out = [0] * len(values)
    for i in range(len(values) - 1, -1, -1):
        out[i] = running * prefix[i] % p
        running = running * values[i] % p
    return out


def legendre(a: int, p: int) -> int:
    """1 if a is a nonzero square mod p, −1 if it isn't, 0 if a ≡ 0 (Euler's criterion)."""
    t = pow(a, (p - 1) // 2, p)
    return -1 if t == p - 1 else t


def sqrt_mod(a: int, p: int) -> int | None:
    """A square root of a modulo an odd prime p by Tonelli–Shanks, or None if a is not a square."""
    a %= p
    if a == 0:
        return 0
    if legendre(a, p) != 1:
        return None
    if p % 4 == 3:  # the common shortcut, used by secp256k1 and P-256
        return pow(a, (p + 1) // 4, p)
    # Write p − 1 = q·2^s with q odd, and find any non-residue z.
    q, s = p - 1, 0
    while q % 2 == 0:
        q, s = q // 2, s + 1
    z = 2
    while legendre(z, p) != -1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(a, q, p), pow(a, (q + 1) // 2, p)
    # Invariant: r² = a·t, and t has order dividing 2^(m−1).
    while t != 1:
        i, t2 = 0, t
        while t2 != 1:
            t2, i = t2 * t2 % p, i + 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t, r = i, b * b % p, t * b * b % p, r * b % p
    return r


# Deterministic Miller–Rabin witnesses: correct for every n below 3.3 × 10^24.
_WITNESSES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)


def is_probable_prime(n: int, rounds: int = 40, rng: random.Random | None = None) -> bool:
    if n < 2:
        return False
    for w in _WITNESSES:
        if n % w == 0:
            return n == w
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    bases = _WITNESSES if n < 3_317_044_064_679_887_385_961_981 else [
        (rng or random).randrange(2, n - 1) for _ in range(rounds)]
    for a in bases:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def random_prime(bits: int, rng: random.Random, congruent_3_mod_4: bool = False) -> int:
    """A uniformly chosen prime with exactly `bits` bits."""
    while True:
        p = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        if congruent_3_mod_4:
            p |= 3
        if is_probable_prime(p, rng=rng):
            return p
