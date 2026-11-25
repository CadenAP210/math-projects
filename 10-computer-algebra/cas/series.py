"""Taylor series by truncated power-series arithmetic.

A series is a list of exact coefficients [c₀, c₁, …, cₙ] in powers of h = x − a. Sums and products are the usual
truncated convolutions. Functions are composed through the differential equations they satisfy, which give each
new coefficient from the earlier ones (no symbolic differentiation, so the expressions stay small):

    exp:   E′ = u′E               eₙ = (1/n) Σₖ k·uₖ·eₙ₋ₖ
    log:   (1 + v)·L′ = v′
    sin, cos together:  S′ = C·u′,  C′ = −S·u′
    atan:  (1 + u²)·A′ = u′
    g^r (g₀ ≠ 0):       fₙ = 1/(n·g₀) Σₖ ((r + 1)k − n)·gₖ·fₙ₋ₖ      (J. C. P. Miller)

Each function is first split at the expansion point: exp(c₀ + u) = exp(c₀)·exp(u), sin(c₀ + u) =
sin c₀·cos u + cos c₀·sin u, log(c₀ + u) = log c₀ + log(1 + u/c₀), and so on.
"""

from __future__ import annotations

from fractions import Fraction

from .expr import (MINUS_ONE, ONE, ZERO, Add, Const, Expr, Fn, Mul, Num, Pow, Sym, canon, expand, free_symbols,
                   subs)

Q = Fraction


def _c(e):
    return canon(e)


def _add(a, b):
    return [_c(Add(x, y)) for x, y in zip(a, b)]


def _scale(a, k):
    return [_c(Mul(k, x)) for x in a]


def _mul(a, b):
    n = len(a)
    return [_c(Add(*[Mul(a[i], b[k - i]) for i in range(k + 1)])) for k in range(n)]


def _deriv(a):
    return [_c(Mul(Num(k), a[k])) for k in range(1, len(a))] + [ZERO]


def _integ(a, c0):
    return [c0] + [_c(Mul(Num(Q(1, k)), a[k - 1])) for k in range(1, len(a))]


def _exp0(u):
    """exp(u) with u₀ = 0."""
    n = len(u)
    e = [ONE] + [ZERO] * (n - 1)
    for m in range(1, n):
        e[m] = _c(Mul(Num(Q(1, m)), Add(*[Mul(Num(k), u[k], e[m - k]) for k in range(1, m + 1)])))
    return e


def _sincos0(u):
    """(sin u, cos u) with u₀ = 0."""
    n = len(u)
    s = [ZERO] * n
    c = [ONE] + [ZERO] * (n - 1)
    for m in range(1, n):
        s[m] = _c(Mul(Num(Q(1, m)), Add(*[Mul(Num(k), u[k], c[m - k]) for k in range(1, m + 1)])))
        c[m] = _c(Mul(Num(Q(-1, m)), Add(*[Mul(Num(k), u[k], s[m - k]) for k in range(1, m + 1)])))
    return s, c


def _inv(g):
    """1/g with g₀ ≠ 0."""
    return _power(g, Num(-1))


def _power(g, r: Expr):
    """g^r with g₀ ≠ 0, by Miller's recurrence."""
    n = len(g)
    g0 = g[0]
    if g0 == ZERO:
        raise ValueError("not analytic at the expansion point")
    f = [_c(Pow(g0, r))] + [ZERO] * (n - 1)
    inv = _c(Pow(g0, MINUS_ONE))
    for m in range(1, n):
        terms = [Mul(Add(Mul(Add(r, ONE), Num(k)), Num(-m)), g[k], f[m - k]) for k in range(1, m + 1)]
        f[m] = _c(expand(Mul(Num(Q(1, m)), inv, Add(*terms))))
    return f


def _series(e: Expr, x: Sym, a: Expr, n: int):
    if x not in free_symbols(e):
        return [e] + [ZERO] * n
    t = type(e)
    if t is Sym:
        return [a, ONE] + [ZERO] * (n - 1)
    if t is Add:
        out = [ZERO] * (n + 1)
        for arg in e.args:
            out = _add(out, _series(arg, x, a, n))
        return out
    if t is Mul:
        out = [ONE] + [ZERO] * n
        for arg in e.args:
            out = _mul(out, _series(arg, x, a, n))
        return out
    if t is Pow:
        b, r = e.base, e.exp
        if x in free_symbols(r):
            return _series(Fn("exp", Mul(r, Fn("log", b))), x, a, n)
        g = _series(b, x, a, n)
        if g[0] == ZERO:
            if isinstance(r, Num) and r.value.denominator == 1 and r.value >= 0:
                out = [ONE] + [ZERO] * n
                for _ in range(int(r.value)):
                    out = _mul(out, g)
                return out
            raise ValueError(f"{e} is not analytic at {x} = {a}")
        return _power(g, r)
    # Fn
    u = _series(e.arg, x, a, n)
    c0 = u[0]
    v = [ZERO] + u[1:]
    if e.name == "exp":
        return _scale(_exp0(v), _c(Fn("exp", c0)))
    if e.name in ("sin", "cos", "tan"):
        s, c = _sincos0(v)
        sa, ca = _c(Fn("sin", c0)), _c(Fn("cos", c0))
        sin = _add(_scale(c, sa), _scale(s, ca))
        cos = _add(_scale(c, ca), _scale(s, _c(Mul(MINUS_ONE, sa))))
        if e.name == "sin":
            return sin
        if e.name == "cos":
            return cos
        return _mul(sin, _inv(cos))
    if e.name == "log":
        if c0 == ZERO:
            raise ValueError(f"log is not analytic at {x} = {a}")
        w = _scale(v, _c(Pow(c0, MINUS_ONE)))  # log(c0 (1 + w))
        one_w = [ONE] + w[1:]
        L = _integ(_mul(_deriv(w), _inv(one_w)), _c(Fn("log", c0)))
        return L
    if e.name == "atan":
        den = _add([ONE] + [ZERO] * n, _mul(u, u))
        return _integ(_mul(_deriv(u), _inv(den)), _c(Fn("atan", c0)))
    raise ValueError(e.name)


def taylor(e: Expr, x: Sym, a=0, order: int = 6):
    """Coefficients c₀ … c_order of the Taylor series of e about x = a."""
    a = canon(a if isinstance(a, Expr) else Num(a))
    coeffs = _series(canon(e), x, a, order)
    return [canon(expand(c)) for c in coeffs]


def taylor_expr(e: Expr, x: Sym, a=0, order: int = 6) -> Expr:
    a_ = canon(a if isinstance(a, Expr) else Num(a))
    h = x if a_ == ZERO else Add(x, Mul(MINUS_ONE, a_))
    cs = taylor(e, x, a_, order)
    return canon(Add(*[Mul(c, Pow(h, Num(k))) for k, c in enumerate(cs) if c != ZERO]))


__all__ = ["taylor", "taylor_expr", "Const", "subs"]
