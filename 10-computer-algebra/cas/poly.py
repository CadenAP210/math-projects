"""Univariate polynomials over ℚ, as dense coefficient lists (constant term first).

Division with remainder, the Euclidean GCD (made monic), the extended Euclidean algorithm, Yun's square-free
decomposition, rational roots by the rational root theorem, resultants, and complete factorization over ℚ.

Two factoring methods: Berlekamp–Zassenhaus (see zassenhaus.py), and the classical one, rational roots followed by
Kronecker's method, which finds a factor of degree d by trying, for every choice of divisors of f(a₀), …, f(a_d),
the polynomial interpolating them. Kronecker is exact but exponential; it is kept as an independent check.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import product
from math import gcd, lcm

Q = Fraction


class Poly:
    __slots__ = ("c",)

    def __init__(self, coeffs=()):
        c = [Q(x) for x in coeffs]
        while c and c[-1] == 0:
            c.pop()
        self.c = c

    # ----------------------------------------------------------------------------------------------- basics
    @classmethod
    def x(cls):
        return cls([0, 1])

    @classmethod
    def const(cls, a):
        return cls([a])

    @property
    def deg(self) -> int:
        return len(self.c) - 1  # −1 for the zero polynomial

    @property
    def lc(self) -> Fraction:
        return self.c[-1] if self.c else Q(0)

    def __bool__(self):
        return bool(self.c)

    def __eq__(self, o):
        return isinstance(o, Poly) and self.c == o.c

    def __hash__(self):
        return hash(tuple(self.c))

    def __repr__(self):
        return f"Poly({[str(x) for x in self.c]})"

    def __add__(self, o):
        o = _p(o)
        n = max(len(self.c), len(o.c))
        return Poly([(self.c[i] if i < len(self.c) else 0) + (o.c[i] if i < len(o.c) else 0) for i in range(n)])

    __radd__ = __add__

    def __neg__(self):
        return Poly([-a for a in self.c])

    def __sub__(self, o):
        return self + (-_p(o))

    def __rsub__(self, o):
        return _p(o) - self

    def __mul__(self, o):
        o = _p(o)
        if not self.c or not o.c:
            return Poly()
        out = [Q(0)] * (len(self.c) + len(o.c) - 1)
        for i, a in enumerate(self.c):
            if a:
                for j, b in enumerate(o.c):
                    out[i + j] += a * b
        return Poly(out)

    __rmul__ = __mul__

    def __pow__(self, n: int):
        out, b = Poly([1]), self
        while n:
            if n & 1:
                out = out * b
            b = b * b
            n >>= 1
        return out

    def __call__(self, x):
        acc = 0
        for a in reversed(self.c):
            acc = acc * x + a
        return acc

    def divmod(self, d: "Poly"):
        if not d:
            raise ZeroDivisionError("division by the zero polynomial")
        r = list(self.c)
        q = [Q(0)] * max(0, len(r) - len(d.c) + 1)
        inv = 1 / d.lc
        for k in range(len(r) - len(d.c), -1, -1):
            f = r[k + len(d.c) - 1] * inv
            q[k] = f
            if f:
                for j, b in enumerate(d.c):
                    r[k + j] -= f * b
        return Poly(q), Poly(r[: len(d.c) - 1])

    def __floordiv__(self, d):
        return self.divmod(_p(d))[0]

    def __mod__(self, d):
        return self.divmod(_p(d))[1]

    def monic(self) -> "Poly":
        return Poly([a / self.lc for a in self.c]) if self.c else self

    def diff(self) -> "Poly":
        return Poly([i * a for i, a in enumerate(self.c)][1:])

    def compose(self, g: "Poly") -> "Poly":
        out = Poly()
        for a in reversed(self.c):
            out = out * g + a
        return out

    def primitive(self):
        """(content, primitive integer polynomial with positive leading coefficient)."""
        if not self.c:
            return Q(0), self
        den = lcm(*(a.denominator for a in self.c))
        ints = [int(a * den) for a in self.c]
        g = 0
        for v in ints:
            g = gcd(g, v)
        if ints[-1] < 0:
            g = -g
        return Q(g, den), Poly([v // g for v in ints])


def _p(o) -> Poly:
    return o if isinstance(o, Poly) else Poly([o])


def pgcd(a: Poly, b: Poly) -> Poly:
    """Monic greatest common divisor by the Euclidean algorithm."""
    while b:
        a, b = b, a % b
    return a.monic()


def ext_gcd(a: Poly, b: Poly):
    """(g, s, t) with s·a + t·b = g = gcd(a, b), g monic."""
    r0, r1, s0, s1, t0, t1 = a, b, Poly([1]), Poly(), Poly(), Poly([1])
    while r1:
        q, r = r0.divmod(r1)
        r0, r1 = r1, r
        s0, s1 = s1, s0 - q * s1
        t0, t1 = t1, t0 - q * t1
    lc = r0.lc
    return r0.monic(), Poly([x / lc for x in s0.c]), Poly([x / lc for x in t0.c])


def squarefree(f: Poly):
    """Yun's algorithm: f = lc · Π aᵢⁱ with the aᵢ square-free and pairwise coprime. Returns (lc, [a₁, a₂, …])."""
    lc = f.lc
    f = f.monic()
    out = []
    df = f.diff()
    a = pgcd(f, df)
    b = f // a
    c = df // a
    d = c - b.diff()
    while b.deg > 0:
        a = pgcd(b, d)
        out.append(a)
        b = b // a
        c = d // a
        d = c - b.diff()
    while out and out[-1].deg == 0:
        out.pop()
    return lc, out


def _divisors(n: int):
    n = abs(n)
    if n == 0:
        return [0]
    small = [d for d in range(1, int(n**0.5) + 1) if n % d == 0]
    return sorted(set(small + [n // d for d in small]))


def rational_roots(f: Poly) -> list:
    """All rational roots, each once: the linear factors from Berlekamp–Zassenhaus. (Trying every p/q with
    p | a₀ and q | aₙ needs the divisors of the coefficients, which is hopeless for the large coefficients of a
    Rothstein–Trager resultant.)"""
    if f.deg < 1:
        return []
    _, facs = factor(f)
    return sorted(-p.c[0] / p.c[1] for p, _ in facs if p.deg == 1)


def rational_roots_by_divisors(f: Poly) -> list:
    """All rational roots, each once, by the rational root theorem: a root p/q in lowest terms has p | a₀ and
    q | aₙ (of the integer form)."""
    if f.deg < 1:
        return []
    _, g = f.primitive()
    c = [int(x) for x in g.c]
    roots = []
    k = 0
    while c[k] == 0:
        k += 1
    if k:
        roots.append(Q(0))
    for p in _divisors(c[k]):
        for q in _divisors(c[-1]):
            for r in (Q(p, q), Q(-p, q)):
                if r not in roots and g(r) == 0:
                    roots.append(r)
    return sorted(roots)


def _interpolate(xs, ys) -> Poly:
    """Lagrange interpolation over ℚ."""
    out = Poly()
    for i, (xi, yi) in enumerate(zip(xs, ys)):
        term = Poly([yi])
        for j, xj in enumerate(xs):
            if j != i:
                term = term * Poly([-Q(xj), 1]) * Q(1, xi - xj)
        out = out + term
    return out


def kronecker_factor(f: Poly, limit: int = 200000):
    """A nontrivial factor of a primitive integer polynomial f, or None if f is irreducible over ℚ.
    Gives up (returns False) if the search would try more than `limit` candidates."""
    n = f.deg
    for d in range(1, n // 2 + 1):
        pts = []
        x = 0
        while len(pts) < d + 1:
            v = f(Q(x))
            if v == 0:
                return Poly([-x, 1])
            pts.append((x, int(v)))
            x = -x if x > 0 else -x + 1
        choices = []
        for _, v in pts:
            ds = _divisors(v)
            choices.append(ds + [-t for t in ds])
        total = 1
        for c in choices:
            total *= len(c)
        if total > limit:
            return False
        xs = [p for p, _ in pts]
        for ys in product(*choices):
            g = _interpolate(xs, ys)
            if g.deg != d:
                continue
            if any(a.denominator != 1 for a in g.c):
                continue
            q, r = f.divmod(g)
            if not r and all(a.denominator == 1 for a in q.c):
                return g
    return None


def factor(f: Poly, method: str = "zassenhaus", info: list | None = None):
    """Complete factorization over ℚ: (constant, [(irreducible primitive factor, multiplicity), …]).

    Yun's square-free decomposition first; each square-free part is then split by Berlekamp–Zassenhaus
    (`method="zassenhaus"`, the default) or by rational roots plus Kronecker's method (`method="kronecker"`, slow
    above degree 6 but independent, so the tests use it as a cross-check)."""
    from .zassenhaus import zassenhaus

    if f.deg < 1:
        return f.lc, []
    _, g = f.primitive()
    _, parts = squarefree(g)
    out = []
    for mult, a in enumerate(parts, start=1):
        if a.deg < 1:
            continue
        _, a = a.primitive()
        if method == "zassenhaus":
            d: dict = {}
            hs = zassenhaus([int(v) for v in a.c], info=d)
            if info is not None and a.deg > 1:
                info.append({"degree": a.deg, **d})
            for h in hs:
                out.append((Poly(h), mult))
            continue
        for r in rational_roots_by_divisors(a):
            lin = Poly([-r.numerator, r.denominator])
            a = a // lin
            out.append((lin, mult))
        stack = [a] if a.deg >= 1 else []
        while stack:
            h = stack.pop()
            _, h = h.primitive()
            if h.deg <= 1:
                out.append((h, mult))
                continue
            k = kronecker_factor(h, limit=10**7) if h.deg >= 4 else None  # quadratics and cubics with no rational root are irreducible
            if not k:
                out.append((h, mult))
            else:
                _, k = k.primitive()
                stack += [k, (h // k)]
    prod = Poly([1])
    for p, m in out:
        prod = prod * p**m
    const = f.lc / prod.lc
    out.sort(key=lambda pm: (pm[0].deg, [str(c) for c in pm[0].c], pm[1]))
    return const, out


def resultant(a: Poly, b: Poly):
    """Resultant by the Euclidean algorithm over ℚ."""
    if a.deg < 0 or b.deg < 0:
        return Q(0)
    if a.deg == 0:
        return a.lc ** b.deg
    if b.deg == 0:
        return b.lc ** a.deg
    r = a % b
    if not r:
        return Q(0)
    sign = -1 if (a.deg * b.deg) % 2 else 1
    return sign * b.lc ** (a.deg - r.deg) * resultant(b, r)
