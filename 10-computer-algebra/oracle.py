"""SymPy as the test oracle: translating our expressions and polynomials into SymPy objects. Only the tests and
scripts/differential.py import this; the engine itself never uses SymPy."""

from __future__ import annotations

import sympy as sp

from cas.expr import Add, Const, Fn, Mul, Num, Pow, Sym

SP_FN = {"sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "exp": sp.exp, "log": sp.log, "atan": sp.atan}


def to_sympy(e):
    t = type(e)
    if t is Num:
        return sp.Rational(e.value.numerator, e.value.denominator)
    if t is Sym:
        return sp.Symbol(e.name)
    if t is Const:
        return sp.I if e.name == "I" else sp.pi
    if t is Add:
        return sp.Add(*[to_sympy(a) for a in e.args], evaluate=False)
    if t is Mul:
        return sp.Mul(*[to_sympy(a) for a in e.args], evaluate=False)
    if t is Pow:
        return sp.Pow(to_sympy(e.base), to_sympy(e.exp), evaluate=False)
    return SP_FN[e.name](to_sympy(e.arg), evaluate=False)


def poly_to_sympy(p, x="x"):
    X = sp.Symbol(x)
    return sp.Poly([sp.Rational(c.numerator, c.denominator) for c in reversed(p.c)], X, domain="QQ")
