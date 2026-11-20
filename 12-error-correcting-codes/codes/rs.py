"""Reed–Solomon codes over GF(2⁸).

A codeword is a polynomial c(x) of degree < n that is a multiple of the generator
    g(x) = (x − α^fcr)(x − α^(fcr+1)) … (x − α^(fcr+nsym−1)),
so it vanishes at those nsym consecutive powers of α. With nsym = n − k check symbols the code corrects any
e errors and f erasures (errors at known positions) with 2e + f ≤ nsym, because two codewords differ in at
least nsym + 1 places (the Singleton bound, met with equality).

Decoding, given the received word r = c + e:
1. Syndromes S_j = r(α^(fcr+j)) = e(α^(fcr+j)). All zero means no detectable error.
2. Berlekamp–Massey finds the shortest linear recurrence the syndromes satisfy: the error locator
   Λ(x) = ∏(1 − X_k x), whose roots are the inverses of the error locations X_k = α^(position).
3. Chien search tries every position.
4. Forney's formula gives each error value: e_k = X_k^(1−fcr) Ω(X_k⁻¹) / Λ'(X_k⁻¹),
   with the evaluator Ω(x) = S(x)Λ(x) mod x^nsym.

Codewords are lists of byte values in transmission order, the leading coefficient first. Position i of an
n-symbol word is the coefficient of x^(n−1−i). Internally Λ, Ω and S are kept lowest power first, the
natural order for the recurrence. QR codes use fcr = 0; CCSDS and many textbooks use fcr = 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .gf256 import EXP, LOG, div, mul, poly_divmod, poly_eval, poly_mul


class DecodeError(ValueError):
    pass


def generator(nsym: int, fcr: int = 0) -> list[int]:
    g = [1]
    for i in range(nsym):
        g = poly_mul(g, [1, EXP[(fcr + i) % 255]])
    return g


def encode(message: list[int], nsym: int, fcr: int = 0) -> list[int]:
    """Systematic encoding: append the remainder of message·x^nsym divided by g(x)."""
    if len(message) + nsym > 255:
        raise ValueError("a Reed–Solomon codeword over GF(256) has at most 255 symbols")
    _, remainder = poly_divmod(list(message) + [0] * nsym, generator(nsym, fcr))
    return list(message) + remainder


def syndromes(word: list[int], nsym: int, fcr: int = 0) -> list[int]:
    return [poly_eval(word, EXP[(fcr + j) % 255]) for j in range(nsym)]


def _eval_low(p: list[int], x: int) -> int:
    """Evaluate a lowest-power-first polynomial."""
    y = 0
    for c in reversed(p):
        y = mul(y, x) ^ c
    return y


def berlekamp_massey(S: list[int], erasure_locator: list[int] | None = None) -> list[int]:
    """The shortest LFSR C(x) (lowest power first, C[0] = 1) generating the syndromes.

    Starting from the erasure locator Γ(x) instead of 1 makes it find the error locator for the unknown
    errors on top of the known erasures (Blahut's errors-and-erasures form).
    """
    C = list(erasure_locator or [1])
    B = list(C)
    f = len(C) - 1
    L, m, b = f, 1, 1
    for n in range(f, len(S)):
        d = 0
        for i in range(min(len(C), n + 1)):
            if C[i] and S[n - i]:
                d ^= mul(C[i], S[n - i])
        if d == 0:
            m += 1
            continue
        coef = div(d, b)
        shifted = [0] * m + [mul(coef, x) for x in B]
        new = [0] * max(len(C), len(shifted))
        for i, x in enumerate(C):
            new[i] ^= x
        for i, x in enumerate(shifted):
            new[i] ^= x
        if 2 * L <= n + f:
            B, b, L, m = C, d, n + 1 + f - L, 1
        else:
            m += 1
        C = new
    while len(C) > 1 and C[-1] == 0:
        C.pop()
    return C


@dataclass
class Decoded:
    message: list[int]
    errors: list[int] = field(default_factory=list)  # positions corrected that weren't flagged
    erasures: list[int] = field(default_factory=list)
    syndromes: list[int] = field(default_factory=list)
    locator: list[int] = field(default_factory=list)


def decode(word: list[int], nsym: int, fcr: int = 0, erasures: list[int] | None = None) -> Decoded:
    """Correct up to e errors and f erasures with 2e + f ≤ nsym, or raise DecodeError."""
    n = len(word)
    erasures = sorted(set(erasures or []))
    if len(erasures) > nsym:
        raise DecodeError(f"{len(erasures)} erasures is more than the {nsym} check symbols can fill")
    r = list(word)
    for i in erasures:
        r[i] = 0  # any value works; zero keeps the arithmetic simple
    S = syndromes(r, nsym, fcr)
    if not any(S):
        return Decoded(r[: n - nsym], [], erasures, S, [1])

    # Erasure locator Γ(x) = ∏ (1 − X_i x) over the known positions.
    gamma = [1]
    for i in erasures:
        X = EXP[n - 1 - i]
        gamma = [a ^ (mul(X, gamma[j - 1]) if j else 0) for j, a in enumerate(gamma + [0])]
    lam = berlekamp_massey(S, gamma)
    degree = len(lam) - 1
    if 2 * (degree - len(erasures)) + len(erasures) > nsym:
        raise DecodeError("too many errors: the locator is longer than the code can support")

    # Chien search: position i is in error when Λ(X_i⁻¹) = 0.
    positions = [i for i in range(n) if _eval_low(lam, EXP[(255 - (n - 1 - i)) % 255]) == 0]
    if len(positions) != degree:
        raise DecodeError(f"the locator has degree {degree} but only {len(positions)} roots among the positions")

    # Forney: e = X^(1−fcr) Ω(X⁻¹) / Λ'(X⁻¹), with Ω = S·Λ mod x^nsym.
    omega = [0] * nsym
    for i, s in enumerate(S):
        if s:
            for j, c in enumerate(lam):
                if i + j < nsym and c:
                    omega[i + j] ^= mul(s, c)
    deriv = [lam[i] if i % 2 == 1 else 0 for i in range(1, len(lam))]  # char 2: only odd powers survive
    for i in positions:
        power = n - 1 - i
        x_inv = EXP[(255 - power) % 255]
        denom = _eval_low(deriv, x_inv)
        if denom == 0:
            raise DecodeError("repeated root in the error locator")
        magnitude = mul(EXP[((1 - fcr) * power) % 255], div(_eval_low(omega, x_inv), denom))
        r[i] ^= magnitude
    if any(syndromes(r, nsym, fcr)):
        raise DecodeError("correction left nonzero syndromes")
    flagged = set(erasures)
    return Decoded(r[: n - nsym], [i for i in positions if i not in flagged], erasures, S, lam)
