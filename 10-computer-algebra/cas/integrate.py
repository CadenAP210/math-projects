"""Partial fractions and integration of rational functions.

`apart(f, x)` is the full partial-fraction decomposition over ℚ: divide out the polynomial part, factor the
denominator into irreducibles pᵢ^mᵢ, split the numerator between the factors with the extended Euclidean
algorithm (the Chinese remainder theorem for polynomials), then expand each piece in powers of pᵢ.

`integrate(f, x)` follows the rational case of the Risch algorithm:

1. Polynomial division, f = S + A/D with deg A < deg D. S integrates term by term.
2. Hermite reduction. With D's square-free factorization D = Π Dᵢ^i, a term B/V^k (k ≥ 2, V square-free) is
   written with gcd(V, V′) = 1 as B = s·V + t·V′, so that
       ∫ B/V^k = −t / ((k−1)·V^(k−1)) + ∫ (s + t′/(k−1)) / V^(k−1).
   Repeating this leaves the rational part of the answer and an integral with a square-free denominator.
3. Rothstein–Trager. For ∫ A/D with D square-free, the logarithmic part is Σ c·log gcd(A − c·D′, D), summed over
   the roots c of the resultant R(t) = res_x(A − t·D′, D). Every rational root gives a log with a rational
   coefficient, with no factoring of D needed.
4. Whatever is left has irrational residues. Its denominator is factored over ℚ: quadratic factors give the
   familiar arctan (complex roots) or a difference of logs with a square root (real roots); an irreducible factor
   of degree three or more is returned as a sum over its roots, Σ_{p(α)=0} (c(α)/p′(α))·log(x − α), which is exact
   but not in radicals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

from .expr import (HALF, MINUS_ONE, ONE, ZERO, Add, Expr, Fn, Mul, Num, Pow, Sym, canon, evalf)
from .poly import Poly, ext_gcd, factor, pgcd, rational_roots, resultant, squarefree
from .rational import poly_to_expr, ratfun_to_expr, to_ratfun
from .solve import sqrt_rational

Q = Fraction


# --------------------------------------------------------------------------------------- partial fractions

def apart_terms(n: Poly, d: Poly):
    """(polynomial part, [(numerator, irreducible p, k), …]) with n/d = S + Σ c/p^k and deg c < deg p."""
    S, R = n.divmod(d)
    const, facs = factor(d)
    terms = []
    full = [p**m for p, m in facs]
    for (p, m), pm in zip(facs, full):
        cof = Poly([const])
        for other in full:
            if other is not pm:
                cof = cof * other
        g, s, _ = ext_gcd(cof, pm)  # s·cof ≡ 1 (mod p^m)
        A = (R * s) % pm
        # A = Σ_j c_j p^j, deg c_j < deg p
        k = m
        while k > 0:
            A, c = A.divmod(p)
            if c:
                terms.append((c, p, k))
            k -= 1
    terms.sort(key=lambda t: (t[1].deg, [str(v) for v in t[1].c], -t[2]))
    return S, terms


def apart(f: Expr, x: Sym) -> Expr:
    r = to_ratfun(f, x)
    if r is None:
        raise ValueError("partial fractions need a rational function of " + x.name)
    S, terms = apart_terms(*r)
    parts = [poly_to_expr(S, x)]
    for c, p, k in terms:
        parts.append(Mul(poly_to_expr(c, x), Pow(poly_to_expr(p, x), Num(-k))))
    return canon(Add(*parts))


# ---------------------------------------------------------------------------------------------- integration

@dataclass
class RootSum:
    """Σ over the roots α of p of (c(α)/p′(α))·log(x − α)."""
    p: Poly
    c: Poly

    def evalf(self, x0: complex) -> complex:
        import cmath

        dp = self.p.diff()
        return sum(self.c(a) / dp(a) * cmath.log(x0 - a) for a in poly_roots(self.p))


@dataclass
class Integral:
    expr: Expr
    rootsums: list = field(default_factory=list)
    steps: list = field(default_factory=list)

    def evalf(self, x: Sym, x0) -> complex:
        return evalf(self.expr, {x: x0}) + sum(r.evalf(x0) for r in self.rootsums)

    def derivative(self, x: Sym) -> Expr:
        """The exact derivative. A root sum differentiates to Σ c(α)/(p′(α)(x − α)) = c(x)/p(x), the
        partial-fraction expansion of c/p over its simple roots."""
        from .diff import diff

        parts = [diff(self.expr, x)]
        for r in self.rootsums:
            parts.append(ratfun_to_expr(r.c, r.p, x))
        return canon(Add(*parts))


def poly_roots(p: Poly, iters: int = 500):
    """All complex roots, by the Durand–Kerner iteration (numerical; used only for checks and root sums)."""
    n = p.deg
    c = [complex(v) / complex(p.lc) for v in p.c]
    z = [(0.4 + 0.9j) ** k for k in range(n)]
    for _ in range(iters):
        new = []
        for i, zi in enumerate(z):
            num = sum(c[k] * zi**k for k in range(n + 1))
            den = 1
            for j, zj in enumerate(z):
                if j != i:
                    den *= zi - zj
            new.append(zi - num / den)
        done = max(abs(a - b) for a, b in zip(new, z)) < 1e-15
        z = new
        if done:
            break
    return z


def _interp_resultant(A: Poly, D: Poly) -> Poly:
    """R(t) = res_x(D, A − t·D′), found by evaluating at deg D + 1 points and interpolating.

    The order matters: with D monic, res(D, g) = Π_{D(β)=0} g(β) whatever the degree of g, while res(g, D) carries
    a sign (−1)^(deg g · deg D) that jumps at the values of t where the degree of A − t·D′ drops, which would
    corrupt the interpolation. The roots are the same either way."""
    from .poly import _interpolate

    dD = D.diff()
    ts = list(range(D.deg + 1))
    vals = [resultant(D, A - dD * t) for t in ts]
    return _interpolate(ts, vals)


def integrate(f: Expr, x: Sym) -> Integral:
    r = to_ratfun(f, x)
    if r is None:
        raise ValueError("this integrator handles rational functions of " + x.name)
    num, den = r
    steps = []
    X = poly_to_expr(Poly.x(), x)
    S, A = num.divmod(den)
    D = den
    if S:
        steps.append(("Divide out the polynomial part", canon(Add(poly_to_expr(S, x), ratfun_to_expr(A, D, x)))))
    parts = [_int_poly(S, x)]

    # Hermite reduction over the square-free factorization of D
    lc, sq = squarefree(D)
    if any(Di.deg > 0 for i, Di in enumerate(sq) if i > 0):
        steps.append(("Square-free factorization of the denominator",
                      canon(Mul(*[Pow(poly_to_expr(Di, x), Num(i + 1)) for i, Di in enumerate(sq) if Di.deg > 0]))))
    rational = []
    logpart_num, logpart_den = Poly(), Poly([1])
    if A:
        # split A/D across the square-free factors D_i^i
        blocks = [(Di, i + 1) for i, Di in enumerate(sq) if Di.deg > 0]
        full = [Di**k for Di, k in blocks]
        for (V, k), Vk in zip(blocks, full):
            cof = Poly([lc])
            for other in full:
                if other is not Vk:
                    cof = cof * other
            _, s, _ = ext_gcd(cof, Vk)
            B = (A * s) % Vk
            while k > 1:
                g, s1, t1 = ext_gcd(V, V.diff())  # s1·V + t1·V′ = 1
                t = (B * t1) % V
                s = (B - t * V.diff()) // V
                rational.append((-t * Q(1, k - 1), V, k - 1))
                B = s + t.diff() * Q(1, k - 1)
                k -= 1
            logpart_num, logpart_den = logpart_num * V + B * logpart_den, logpart_den * V
        if rational:
            rat = canon(Add(*[Mul(poly_to_expr(c, x), Pow(poly_to_expr(V, x), Num(-k))) for c, V, k in rational]))
            steps.append(("Hermite reduction gives the rational part", rat))
            parts.append(rat)
    rootsums = []
    if logpart_num:
        g = pgcd(logpart_num, logpart_den)
        a, d = logpart_num // g, logpart_den // g
        lcd = d.lc
        a, d = Poly([v / lcd for v in a.c]), d.monic()
        steps.append(("Left to integrate, with a square-free denominator", ratfun_to_expr(a, d, x)))
        R = _interp_resultant(a, d)
        if R.deg > 0:
            steps.append((f"Rothstein–Trager resultant res_{x.name}(D, A − t·D′)", poly_to_expr(R, Sym("t"))))
        logs = []
        rest_n, rest_d = a, d
        for c in rational_roots(R) if R.deg > 0 else []:
            G = pgcd(a - d.diff() * c, d)
            if G.deg > 0:
                logs.append(Mul(Num(c), Fn("log", poly_to_expr(G, x))))
                # subtract c·G′/G
                rest_n, rest_d = rest_n * G - G.diff() * rest_d * c, rest_d * G
                h = pgcd(rest_n, rest_d) if rest_n else rest_d
                rest_n, rest_d = rest_n // h, rest_d // h
                lcr = rest_d.lc
                rest_n, rest_d = Poly([v / lcr for v in rest_n.c]), rest_d.monic()
        if logs:
            L = canon(Add(*logs))
            steps.append(("Each rational root c gives c·log gcd(A − c·D′, D)", L))
            parts.append(L)
        if rest_n:
            more, rs = _irrational(rest_n, rest_d, x)
            if more != ZERO:
                steps.append(("The remaining residues are irrational: arctan and log terms", more))
            parts.append(more)
            rootsums += rs
    total = canon(Add(*parts))
    return Integral(total, rootsums, steps)


def _int_poly(S: Poly, x: Sym) -> Expr:
    return poly_to_expr(Poly([0] + [c / (i + 1) for i, c in enumerate(S.c)]), x) if S else ZERO


def _irrational(n: Poly, d: Poly, x: Sym):
    """∫ n/d with d square-free and no rational residues."""
    _, terms = apart_terms(n, d)
    out, rootsums = [], []
    X = x
    for c, p, k in terms:
        assert k == 1
        if p.deg == 2:
            out.append(_quadratic(c, p, X))
        elif p.deg == 1:
            out.append(Mul(Num(c.lc / p.lc), Fn("log", poly_to_expr(p.monic(), X))))
        else:
            rootsums.append(RootSum(p.monic(), Poly([v / p.lc for v in c.c])))
    return canon(Add(*out)) if out else ZERO, rootsums


def _quadratic(c: Poly, p: Poly, x: Sym) -> Expr:
    """∫ (Bx + C)/(x² + bx + e) over ℚ, the quadratic irreducible."""
    lcp = p.lc
    p = p.monic()
    c = Poly([v / lcp for v in c.c])
    B = c.c[1] if len(c.c) > 1 else Q(0)
    C = c.c[0] if c.c else Q(0)
    b, e = p.c[1], p.c[0]
    P = poly_to_expr(p, x)
    out = [Mul(Num(B / 2), Fn("log", P))] if B else []
    k = C - B * b / 2  # coefficient of ∫ dx / p
    if k:
        delta = 4 * e - b * b
        u = Add(Mul(Num(2), x), Num(b))
        if delta > 0:
            r = sqrt_rational(delta)  # √Δ
            out.append(Mul(Num(2 * k), Pow(r, MINUS_ONE), Fn("atan", Mul(u, Pow(r, MINUS_ONE)))))
        else:
            r = sqrt_rational(-delta)
            out.append(Mul(Num(k), Pow(r, MINUS_ONE),
                           Add(Fn("log", canon(Add(u, Mul(MINUS_ONE, r)))), Mul(MINUS_ONE, Fn("log", canon(Add(u, r)))))))
    return canon(Add(*out)) if out else ZERO


__all__ = ["apart", "apart_terms", "integrate", "Integral", "RootSum", "poly_roots", "HALF", "ONE"]
