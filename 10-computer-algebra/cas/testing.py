"""Random expressions and polynomials for the property tests and the SymPy comparison."""

from __future__ import annotations

import random
from fractions import Fraction

from .expr import HALF, Add, Fn, Mul, Num, Pow, Sym

X, Y = Sym("x"), Sym("y")


def rand_num(rng: random.Random):
    if rng.random() < 0.8:
        return Num(rng.randint(-5, 5))
    return Num(Fraction(rng.randint(-9, 9), rng.randint(1, 6)))


def rand_expr(rng: random.Random, depth: int = 3, syms=(X,), funcs=True, roots=True) -> object:
    """An unsimplified random tree. Exponents are small integers (sometimes 1/2 when roots is set)."""
    if depth == 0 or rng.random() < 0.25:
        return rng.choice(syms) if rng.random() < 0.6 else rand_num(rng)
    r = rng.random()
    if r < 0.35:
        return Add(*[rand_expr(rng, depth - 1, syms, funcs, roots) for _ in range(rng.randint(2, 3))])
    if r < 0.65:
        return Mul(*[rand_expr(rng, depth - 1, syms, funcs, roots) for _ in range(rng.randint(2, 3))])
    if r < 0.85 or not funcs:
        e = Num(rng.choice([2, 2, 3, -1, -2])) if not roots or rng.random() < 0.85 else HALF
        return Pow(rand_expr(rng, depth - 1, syms, funcs, roots), e)
    return Fn(rng.choice(["sin", "cos", "exp", "log", "atan", "tan"]), rand_expr(rng, depth - 1, syms, funcs, roots))


def rand_poly_coeffs(rng: random.Random, deg: int, lo=-6, hi=6):
    c = [rng.randint(lo, hi) for _ in range(deg)] + [rng.choice([v for v in range(lo, hi + 1) if v])]
    return c
