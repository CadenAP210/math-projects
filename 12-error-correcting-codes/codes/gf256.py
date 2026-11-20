"""The finite field GF(2⁸): bytes with carry-less arithmetic.

An element is a polynomial of degree < 8 over GF(2), stored as its bit pattern. Addition is XOR. The
multiplicative group is cyclic of order 255 and α = x (the byte 2) generates it, because the reduction
polynomial x⁸ + x⁴ + x³ + x² + 1 (0x11d, the one QR codes use) is primitive. So every nonzero element is
αⁱ for exactly one i, and multiplication becomes adding logarithms.
"""

from __future__ import annotations

import numpy as np

PRIMITIVE = 0x11D

EXP = [0] * 512  # doubled so that EXP[LOG[a] + LOG[b]] needs no reduction mod 255
LOG = [0] * 256


def _build_tables() -> None:
    x = 1
    for i in range(255):
        EXP[i] = x
        LOG[x] = i
        x <<= 1  # multiply by α
        if x & 0x100:
            x ^= PRIMITIVE
    for i in range(255, 512):
        EXP[i] = EXP[i - 255]


_build_tables()
EXP_NP = np.array(EXP, dtype=np.int32)
LOG_NP = np.array(LOG, dtype=np.int32)


def add(a: int, b: int) -> int:
    return a ^ b


def mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + LOG[b]]


def div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("division by zero in GF(256)")
    if a == 0:
        return 0
    return EXP[LOG[a] + 255 - LOG[b]]


def inv(a: int) -> int:
    return div(1, a)


def power(a: int, e: int) -> int:
    if a == 0:
        return 0 if e else 1
    return EXP[(LOG[a] * e) % 255]


def mul_slow(a: int, b: int) -> int:
    """Shift-and-add multiplication with reduction, the definition the tables are checked against."""
    out = 0
    while b:
        if b & 1:
            out ^= a
        a <<= 1
        if a & 0x100:
            a ^= PRIMITIVE
        b >>= 1
    return out


# ---------- polynomials, coefficient lists with the highest power first ----------
# Highest-first matches transmission order: a codeword's first byte is its leading coefficient.

def poly_scale(p: list[int], c: int) -> list[int]:
    return [mul(a, c) for a in p]


def poly_add(p: list[int], q: list[int]) -> list[int]:
    out = [0] * max(len(p), len(q))
    out[len(out) - len(p):] = p
    for i, c in enumerate(q):
        out[len(out) - len(q) + i] ^= c
    return out


def poly_mul(p: list[int], q: list[int]) -> list[int]:
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a == 0:
            continue
        la = LOG[a]
        for j, b in enumerate(q):
            if b:
                out[i + j] ^= EXP[la + LOG[b]]
    return out


def poly_eval(p: list[int], x: int) -> int:
    """Horner's rule."""
    y = 0
    for c in p:
        y = mul(y, x) ^ c
    return y


def poly_divmod(dividend: list[int], divisor: list[int]) -> tuple[list[int], list[int]]:
    """Synthetic division by a monic-or-not divisor; returns (quotient, remainder)."""
    out = list(dividend)
    lead = divisor[0]
    for i in range(len(dividend) - len(divisor) + 1):
        coef = out[i] = div(out[i], lead) if lead != 1 else out[i]
        if coef:
            lc = LOG[coef]
            for j in range(1, len(divisor)):
                if divisor[j]:
                    out[i + j] ^= EXP[lc + LOG[divisor[j]]]
    split = len(dividend) - len(divisor) + 1
    return out[:split], out[split:]
