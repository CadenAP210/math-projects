"""Exact roots of polynomial equations of degree up to four.

The polynomial is first factored over ℚ, so any degree works as long as every irreducible factor has degree ≤ 4.
Each factor is solved by its own formula:

    degree 1   x = −b/a
    degree 2   the quadratic formula
    degree 3   Cardano: shift to t³ + pt + q, put t = u − p/(3u), so u³ solves a quadratic; the three roots use
               u, ωu, ω²u with ω = (−1 + √3·i)/2. Taking −p/(3u) for the second cube root, rather than an
               independent cube root, keeps the branches consistent.
    degree 4   Ferrari: shift to y⁴ + py² + qy + r, pick a root m of the resolvent cubic
               8m³ + 8pm² + (2p² − 8r)m − q² = 0 (a rational one when it exists), and the quartic splits into the
               two quadratics y² ∓ √(2m)·y + (p/2 + m ± q/(2√(2m))).

Three real roots of an irreducible cubic can't be written with real radicals (the casus irreducibilis), so in that
case the formulas go through complex numbers; the tests check every root numerically.
"""

from __future__ import annotations

from fractions import Fraction

from .expr import (HALF, I, MINUS_ONE, ONE, ZERO, Add, Expr, Mul, Num, Pow, Sym, canon, evalf)
from .poly import Poly, factor, rational_roots
from .rational import poly_to_expr, to_ratfun

Q = Fraction
THIRD = Num(Q(1, 3))


def _perfect_part(n: int, k: int):
    """n = a^k · b with b k-th-power-free; returns (a, b). Trial division, fine for page-sized numbers."""
    a, b, p = 1, n, 2
    while p**k <= b and p < 10**6:
        while b % p**k == 0:
            b //= p**k
            a *= p
        p += 1 if p == 2 else 2
    return a, b


def sqrt_rational(r) -> Expr:
    """√r for rational r in simplest form: √8 → 2√2, √(1/3) → √3/3, √−4 → 2i."""
    r = Q(r)
    if r == 0:
        return ZERO
    neg = r < 0
    r = abs(r)
    n = r.numerator * r.denominator  # √(p/q) = √(pq)/q
    a, b = _perfect_part(n, 2)
    out = Mul(Num(Q(a, r.denominator)), Pow(Num(b), HALF)) if b != 1 else Num(Q(a, r.denominator))
    if neg:
        out = Mul(out, I)
    return canon(out)


def cbrt_rational(r) -> Expr:
    """Real cube root of a rational: ∛16 → 2∛2, ∛−8 → −2."""
    r = Q(r)
    if r == 0:
        return ZERO
    sign = -1 if r < 0 else 1
    r = abs(r)
    n = r.numerator * r.denominator**2  # ∛(p/q) = ∛(p q²)/q
    a, b = _perfect_part(n, 3)
    out = Num(Q(sign * a, r.denominator))
    return canon(Mul(out, Pow(Num(b), THIRD))) if b != 1 else out


def _sqrt(e: Expr) -> Expr:
    e = canon(e)
    if isinstance(e, Num):
        return sqrt_rational(e.value)
    return canon(Pow(e, HALF))


def _cbrt(e: Expr) -> Expr:
    e = canon(e)
    if isinstance(e, Num):
        return cbrt_rational(e.value)
    return canon(Pow(e, THIRD))


def quadratic(a, b, c):
    """Roots of a x² + b x + c with rational (or expression) coefficients."""
    a, b, c = (x if isinstance(x, Expr) else Num(x) for x in (a, b, c))
    disc = canon(Add(Mul(b, b), Mul(Num(-4), a, c)))
    s = _sqrt(disc)
    inv = Pow(Mul(Num(2), a), MINUS_ONE)
    return [canon(Mul(Add(Mul(MINUS_ONE, b), s), inv)), canon(Mul(Add(Mul(MINUS_ONE, b), Mul(MINUS_ONE, s)), inv))]


def cubic(c: Poly):
    """Roots of an irreducible-over-ℚ cubic, by Cardano. Returns (roots, notes)."""
    a3, a2, a1, a0 = c.c[3], c.c[2], c.c[1], c.c[0]
    b, cc, d = a2 / a3, a1 / a3, a0 / a3
    p = cc - b * b / 3
    q = 2 * b**3 / 27 - b * cc / 3 + d
    shift = Num(-b / 3)
    notes = [f"Substitute x = t {'+' if -b / 3 >= 0 else '−'} {abs(b / 3)} to remove the x² term: "
             f"t³ + ({p})t + ({q}) = 0"] if b else [f"Already depressed: t³ + ({p})t + ({q}) = 0"]
    omega = canon(Mul(HALF, Add(MINUS_ONE, Mul(sqrt_rational(3), I))))
    omegas = [ONE, omega, canon(Mul(omega, omega))]
    if p == 0:
        u = cbrt_rational(-q)
        roots = [canon(Add(shift, Mul(w, u))) for w in omegas]
        notes.append(f"p = 0, so t is a cube root of {-q}")
        return roots, notes
    D = q * q / 4 + p**3 / 27
    notes.append(f"Discriminant q²/4 + p³/27 = {D}" + (" < 0: three real roots, reached through complex numbers"
                                                        if D < 0 else ""))
    u3 = canon(Add(Num(-q / 2), sqrt_rational(D)))
    u = _cbrt(u3)
    roots = []
    for w in omegas:
        wu = canon(Mul(w, u))
        roots.append(canon(Add(shift, wu, Mul(Num(-p / 3), Pow(wu, MINUS_ONE)))))
    return roots, notes


def quartic(c: Poly):
    """Roots of an irreducible-over-ℚ quartic, by Ferrari. Returns (roots, notes)."""
    a = [v / c.lc for v in c.c]
    A3, A2, A1, A0 = a[3], a[2], a[1], a[0]
    p = A2 - 3 * A3**2 / 8
    q = A1 - A3 * A2 / 2 + A3**3 / 8
    r = A0 - A3 * A1 / 4 + A3**2 * A2 / 16 - 3 * A3**4 / 256
    shift = Num(-A3 / 4)
    notes = ([f"Substitute x = y {'+' if -A3 / 4 >= 0 else '−'} {abs(A3 / 4)} to remove the x³ term: "
              f"y⁴ + ({p})y² + ({q})y + ({r}) = 0"] if A3 else [])
    if q == 0:
        notes.append("No y term: a quadratic in y²")
        ys = []
        for z in quadratic(1, p, r):
            s = _sqrt(z)
            ys += [s, canon(Mul(MINUS_ONE, s))]
        return [canon(Add(shift, y)) for y in ys], notes
    res = Poly([-q * q, 2 * p * p - 8 * r, 8 * p, 8])
    rr = [m for m in rational_roots(res) if m != 0]
    if rr:
        m = Num(rr[-1])
        notes.append(f"Resolvent cubic 8m³ + {8 * p}m² + {2 * p * p - 8 * r}m − {q * q} = 0 has the rational root "
                     f"m = {rr[-1]}")
    else:
        ms, sub = cubic(res)
        # pick a root with 2m not on the negative real axis branch issue: any nonzero root works algebraically
        m = max(ms, key=lambda e: abs(evalf(e)))
        notes.append("Resolvent cubic has no rational root; using a Cardano root")
    w = _sqrt(Mul(Num(2), m))
    ys = []
    for s in (1, -1):
        # y² − s·w·y + (p/2 + m + s·q/(2w)) = 0
        const = canon(Add(Num(p / 2), m, Mul(Num(s * q / 2), Pow(w, MINUS_ONE))))
        ys += quadratic(ONE, canon(Mul(Num(-s), w)), const)
    return [canon(Add(shift, y)) for y in ys], notes


def solve_poly(f: Poly):
    """Exact roots of f with multiplicity, plus explanation steps: ([(root, multiplicity)], steps)."""
    if f.deg < 1:
        raise ValueError("not an equation in the variable")
    const, facs = factor(f)
    steps = []
    roots = []
    for p, m in facs:
        n = p.deg
        if n == 1:
            r = [Num(-p.c[0] / p.c[1])]
            how = "x = −b/a"
            notes = []
        elif n == 2:
            r = quadratic(p.c[2], p.c[1], p.c[0])
            how = "quadratic formula"
            notes = [f"Discriminant {p.c[1] ** 2 - 4 * p.c[2] * p.c[0]}"]
        elif n == 3:
            r, notes = cubic(p)
            how = "Cardano's formula"
        elif n == 4:
            r, notes = quartic(p)
            how = "Ferrari's method"
        else:
            raise ValueError(f"an irreducible factor of degree {n} has no general formula in radicals "
                             "(Abel–Ruffini); this solver stops at degree 4")
        steps.append({"factor": p, "mult": m, "method": how, "notes": notes, "roots": r})
        roots += [(x, m) for x in r]
    return roots, steps


def solve(lhs: Expr, x: Sym, rhs: Expr = ZERO):
    """Solve lhs = rhs for x. Returns (roots with multiplicity, steps)."""
    r = to_ratfun(canon(Add(lhs, Mul(MINUS_ONE, rhs))), x)
    if r is None:
        raise ValueError("this solver handles polynomial and rational equations in " + x.name)
    num, den = r
    return solve_poly(num)


__all__ = ["solve", "solve_poly", "quadratic", "cubic", "quartic", "sqrt_rational", "cbrt_rational",
           "poly_to_expr", "Sym"]
