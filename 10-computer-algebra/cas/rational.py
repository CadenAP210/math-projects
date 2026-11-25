"""Converting between expressions and polynomials.

`to_poly(e, x)` reads e as a polynomial in x with rational coefficients, and `to_ratfun(e, x)` as a quotient of two
such polynomials. `MPoly` is a sparse multivariate polynomial over ℚ (a dict from exponent tuples to coefficients),
used for exact equality of rational expressions and for Gröbner bases. In `as_rational_multi` anything that is not
built from symbols by +, × and integer powers (a function, a fractional power, I, π) becomes an opaque generator,
so two expressions are equal as rational functions of their symbols and those atoms exactly when the numerator of
their difference is the zero polynomial.
"""

from __future__ import annotations

from fractions import Fraction

from .expr import ONE, ZERO, Add, Const, Expr, Fn, Mul, Num, Pow, Sym, canon, wrap
from .poly import Poly

Q = Fraction


# ------------------------------------------------------------------------------------------------- univariate

def to_poly(e: Expr, x: Sym):
    """e as a Poly in x over ℚ, or None."""
    e = canon(e)
    t = type(e)
    if t is Num:
        return Poly([e.value])
    if e == x:
        return Poly([0, 1])
    if t is Add:
        out = Poly()
        for a in e.args:
            p = to_poly(a, x)
            if p is None:
                return None
            out = out + p
        return out
    if t is Mul:
        out = Poly([1])
        for a in e.args:
            p = to_poly(a, x)
            if p is None:
                return None
            out = out * p
        return out
    if t is Pow and isinstance(e.exp, Num) and e.exp.value.denominator == 1 and e.exp.value >= 0:
        p = to_poly(e.base, x)
        return None if p is None else p ** int(e.exp.value)
    return None


def to_ratfun(e: Expr, x: Sym):
    """e as (P, Q) with P/Q in ℚ(x), Q monic, or None."""
    e = canon(e)
    t = type(e)
    if t is Num or e == x:
        return to_poly(e, x), Poly([1])
    if t is Add:
        n, d = Poly(), Poly([1])
        for a in e.args:
            r = to_ratfun(a, x)
            if r is None:
                return None
            n, d = n * r[1] + r[0] * d, d * r[1]
        return _lowest(n, d)
    if t is Mul:
        n, d = Poly([1]), Poly([1])
        for a in e.args:
            r = to_ratfun(a, x)
            if r is None:
                return None
            n, d = n * r[0], d * r[1]
        return _lowest(n, d)
    if t is Pow and isinstance(e.exp, Num) and e.exp.value.denominator == 1:
        r = to_ratfun(e.base, x)
        if r is None:
            return None
        k = int(e.exp.value)
        if k >= 0:
            return _lowest(r[0] ** k, r[1] ** k)
        if not r[0]:
            raise ZeroDivisionError("division by zero")
        return _lowest(r[1] ** -k, r[0] ** -k)
    return None


def _lowest(n: Poly, d: Poly):
    from .poly import pgcd

    g = pgcd(n, d) if n else d.monic()
    n, d = n // g, d // g
    lc = d.lc
    return Poly([a / lc for a in n.c]), d.monic()


def poly_to_expr(p: Poly, x: Expr) -> Expr:
    return canon(Add(*[Mul(Num(c), Pow(x, Num(i))) for i, c in enumerate(p.c) if c])) if p else ZERO


def ratfun_to_expr(n: Poly, d: Poly, x: Expr) -> Expr:
    if d == Poly([1]):
        return poly_to_expr(n, x)
    return canon(Mul(poly_to_expr(n, x), Pow(poly_to_expr(d, x), Num(-1))))


# ---------------------------------------------------------------------------------------------- multivariate

class MPoly:
    """Sparse polynomial over ℚ in n variables: {exponent tuple: coefficient}."""

    __slots__ = ("t", "n")

    def __init__(self, terms: dict, n: int):
        self.t = {m: Q(c) for m, c in terms.items() if c}
        self.n = n

    @classmethod
    def const(cls, c, n):
        return cls({(0,) * n: c}, n)

    @classmethod
    def var(cls, i, n):
        return cls({tuple(int(j == i) for j in range(n)): 1}, n)

    def __bool__(self):
        return bool(self.t)

    def __eq__(self, o):
        return isinstance(o, MPoly) and self.t == o.t

    def __hash__(self):
        return hash(frozenset(self.t.items()))

    def __add__(self, o):
        out = dict(self.t)
        for m, c in o.t.items():
            out[m] = out.get(m, 0) + c
        return MPoly(out, self.n)

    def __neg__(self):
        return MPoly({m: -c for m, c in self.t.items()}, self.n)

    def __sub__(self, o):
        return self + (-o)

    def __mul__(self, o):
        if isinstance(o, (int, Fraction)):
            return MPoly({m: c * o for m, c in self.t.items()}, self.n)
        out: dict = {}
        for m1, c1 in self.t.items():
            for m2, c2 in o.t.items():
                m = tuple(a + b for a, b in zip(m1, m2))
                out[m] = out.get(m, 0) + c1 * c2
        return MPoly(out, self.n)

    def __pow__(self, k):
        out, b = MPoly.const(1, self.n), self
        while k:
            if k & 1:
                out = out * b
            b = b * b
            k >>= 1
        return out

    def mul_term(self, mono, c):
        return MPoly({tuple(a + b for a, b in zip(m, mono)): v * c for m, v in self.t.items()}, self.n)

    def __repr__(self):
        return f"MPoly({self.t})"


def _root_atom(x):
    """For b^(p/q) with b a positive rational: (b, p, q), else None."""
    if (isinstance(x, Pow) and isinstance(x.base, Num) and x.base.value > 0 and isinstance(x.exp, Num)
            and x.exp.value.denominator != 1):
        return x.base.value, x.exp.value.numerator, x.exp.value.denominator
    return None


def as_rational_multi(e: Expr):
    """(numerator, denominator, atoms): e as a quotient of MPolys over its symbols and opaque atoms. A rational
    power b^(p/q) of a positive rational is written as gᵖ with g = b^(1/q), and powers of g are reduced with
    g^q = b, so √2·√2 − 2 is recognised as zero. The numerator is then zero only if e is zero, though some zero
    expressions (√2·√3 − √6) are missed."""
    atoms: list = []
    roots: dict = {}  # atom index → (b, q)

    def index(a):
        if a not in atoms:
            atoms.append(a)
        return atoms.index(a)

    def collect(x):
        t = type(x)
        if t is Num:
            return
        r = _root_atom(x)
        if r is not None:
            b, _, q = r
            roots[index(Pow(Num(b), Num(Q(1, q))))] = (b, q)
            return
        if t in (Sym, Const, Fn):
            index(x)
            return
        if t is Pow:
            if isinstance(x.exp, Num) and x.exp.value.denominator == 1:
                collect(x.base)
            else:
                index(x)
            return
        for a in x.args:
            collect(a)

    e = canon(e)
    collect(e)
    n = len(atoms)

    def go(x):
        t = type(x)
        if t is Num:
            return MPoly.const(x.value, n), MPoly.const(1, n)
        r = _root_atom(x)
        if r is not None:
            b, p, q = r
            g = MPoly.var(atoms.index(Pow(Num(b), Num(Q(1, q)))), n)
            return (g**p, MPoly.const(1, n)) if p > 0 else (MPoly.const(1, n), g ** -p)
        if t in (Sym, Const, Fn) or (t is Pow and not (isinstance(x.exp, Num) and x.exp.value.denominator == 1)):
            return MPoly.var(atoms.index(x), n), MPoly.const(1, n)
        if t is Add:
            num, den = MPoly.const(0, n), MPoly.const(1, n)
            for a in x.args:
                p, q = go(a)
                num, den = num * q + p * den, den * q
            return num, den
        if t is Mul:
            num, den = MPoly.const(1, n), MPoly.const(1, n)
            for a in x.args:
                p, q = go(a)
                num, den = num * p, den * q
            return num, den
        p, q = go(x.base)
        k = int(x.exp.value)
        return (p**k, q**k) if k >= 0 else (q ** -k, p ** -k)

    def reduce_roots(P):
        out: dict = {}
        for m, c in P.t.items():
            m = list(m)
            for i, (b, q) in roots.items():
                k, m[i] = divmod(m[i], q)
                c = c * b**k
            out[tuple(m)] = out.get(tuple(m), 0) + c
        return MPoly(out, n)

    num, den = go(e)
    if roots:
        num, den = reduce_roots(num), reduce_roots(den)
    return (ZERO if not num else num), den, atoms


def mpoly_from_expr(e: Expr, gens):
    """e as an MPoly in the given symbols, or None if it is not a polynomial in them over ℚ."""
    gens = list(gens)
    n = len(gens)
    e = canon(e)

    def go(x):
        t = type(x)
        if t is Num:
            return MPoly.const(x.value, n)
        if t is Sym:
            if x not in gens:
                raise ValueError(f"{x} is not one of the variables")
            return MPoly.var(gens.index(x), n)
        if t is Add:
            out = MPoly.const(0, n)
            for a in x.args:
                out = out + go(a)
            return out
        if t is Mul:
            out = MPoly.const(1, n)
            for a in x.args:
                out = out * go(a)
            return out
        if t is Pow and isinstance(x.exp, Num) and x.exp.value.denominator == 1 and x.exp.value >= 0:
            return go(x.base) ** int(x.exp.value)
        raise ValueError(f"{x} is not a polynomial")

    return go(e)


def mpoly_to_expr(p: MPoly, gens) -> Expr:
    terms = []
    for m, c in p.t.items():
        terms.append(Mul(Num(c), *[Pow(g, Num(k)) for g, k in zip(gens, m) if k]))
    return canon(Add(*terms)) if terms else ZERO


__all__ = ["to_poly", "to_ratfun", "poly_to_expr", "ratfun_to_expr", "MPoly", "as_rational_multi",
           "mpoly_from_expr", "mpoly_to_expr", "wrap", "ONE"]
