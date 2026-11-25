"""Symbolic differentiation with a record of the rules used.

Sums differentiate term by term. A product of n factors uses the general product rule Σᵢ f₁⋯fᵢ′⋯fₙ. A power
f^g with a constant exponent uses n·f^(n−1)·f′; with a variable exponent it is rewritten as exp(g·log f). Quotients
are products with a factor raised to −1, so the quotient rule is the product rule plus the power rule, and the chain
rule is applied at every function node.
"""

from __future__ import annotations

from .expr import (HALF, MINUS_ONE, ONE, ZERO, Add, Const, Expr, Fn, Mul, Num, Pow, Sym, canon,
                   free_symbols)


class Steps:
    """Rules used, in order, as (rule, expression, derivative) triples."""

    def __init__(self):
        self.items = []

    def add(self, rule, e, d):
        self.items.append((rule, e, d))


def diff(e: Expr, x: Sym, steps: Steps | None = None) -> Expr:
    return canon(_d(canon(e), x, steps))


def _d(e: Expr, x: Sym, st):
    if x not in free_symbols(e):
        return ZERO
    t = type(e)
    if t is Sym:
        return ONE
    if t is Add:
        out = canon(Add(*[_d(a, x, st) for a in e.args]))
        if st:
            st.add("sum", e, out)
        return out
    if t is Mul:
        terms = []
        for i, f in enumerate(e.args):
            df = _d(f, x, st)
            if df != ZERO:
                terms.append(Mul(*e.args[:i], df, *e.args[i + 1:]))
        out = canon(Add(*terms))
        if st:
            st.add("quotient" if any(_is_reciprocal(f) for f in e.args) else "product", e, out)
        return out
    if t is Pow:
        b, n = e.base, e.exp
        if x not in free_symbols(n):
            db = _d(b, x, st)
            out = canon(Mul(n, Pow(b, canon(Add(n, MINUS_ONE))), db))
            if st:
                st.add("power" if b == x else "power and chain", e, out)
            return out
        # f^g = exp(g log f)
        db, dn = _d(b, x, st), _d(n, x, st)
        out = canon(Mul(e, Add(Mul(dn, Fn("log", b)), Mul(n, db, Pow(b, MINUS_ONE)))))
        if st:
            st.add("exponential (f^g = exp(g log f))", e, out)
        return out
    if t is Fn:
        a = e.arg
        da = _d(a, x, st)
        outer = {
            "sin": lambda: Fn("cos", a),
            "cos": lambda: Mul(MINUS_ONE, Fn("sin", a)),
            "tan": lambda: Add(ONE, Pow(Fn("tan", a), Num(2))),
            "exp": lambda: e,
            "log": lambda: Pow(a, MINUS_ONE),
            "atan": lambda: Pow(Add(ONE, Pow(a, Num(2))), MINUS_ONE),
        }[e.name]()
        out = canon(Mul(outer, da))
        if st:
            st.add(e.name if a == x else f"{e.name} and chain", e, out)
        return out
    return ZERO  # Num, Const


def _is_reciprocal(f):
    return isinstance(f, Pow) and isinstance(f.exp, Num) and f.exp.value < 0


__all__ = ["diff", "Steps", "HALF", "Const"]
