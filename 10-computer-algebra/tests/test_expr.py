import math
import random
from fractions import Fraction

import pytest

from cas import expr as E
from cas.expr import (HALF, I, Add, Mul, Num, Pow, Sym, canon, equal, evalf, expand, fn, measure, sqrt, subs,
                      symbols)
from cas.parse import parse
from cas.testing import rand_expr

x, y = symbols("x y")


def safe_eval(e, env):
    try:
        v = evalf(e, env)
    except (ZeroDivisionError, OverflowError, ValueError):
        return None
    return v if all(math.isfinite(t) for t in (v.real, v.imag)) else None


def random_canon(rng, n=400, depth=4, syms=(Sym("x"),)):
    out = []
    while len(out) < n:
        raw = rand_expr(rng, depth, syms)
        try:
            out.append((raw, canon(raw, check_measure=True)))
        except ZeroDivisionError:
            continue
    return out


def test_basic_rules():
    assert x + x == 2 * x
    assert x * x == x**2
    assert x - x == 0
    assert x / x == 1
    assert x / (2 * x) == Num(Fraction(1, 2))
    assert (x * y) ** 2 / x == x * y**2
    assert I * I == -1 and I**4 == 1 and I**5 == I
    assert fn("exp", x) * fn("exp", y) == fn("exp", x + y)
    assert fn("exp", fn("log", x)) == x
    assert sqrt(Num(4)) == 2 and sqrt(sqrt(Num(2))) == Pow(Num(2), Num(Fraction(1, 4)))
    assert (x**2) ** 3 == x**6
    assert fn("sin", Num(0)) == 0 and fn("cos", E.PI) == -1


def test_measure_decreases_at_every_rewrite(rng):
    """canon(check_measure=True) raises if any rule application fails to lower μ."""
    E._Checker.log = []
    random_canon(rng, 600)
    assert len(E._Checker.log) > 2000  # the check ran on many rewrites


def test_canonical_form_is_idempotent(rng):
    for _, c in random_canon(rng, 300):
        assert canon(c) == c


def test_canonicalization_preserves_value(rng):
    # complex points, so that no log or root is evaluated exactly on its branch cut, where the sign of a zero
    # imaginary part (which differs between equal expressions) decides the branch
    pts = [{"x": 0.37 + 0.11j}, {"x": -1.21 + 0.23j}, {"x": 2.3 + 0.4j}]
    checked = 0
    for raw, c in random_canon(rng, 300):
        for env in pts:
            a, b = safe_eval(raw, env), safe_eval(c, env)
            if a is None or b is None or abs(a) > 1e8:
                continue
            assert abs(a - b) <= 1e-7 * (1 + abs(a)), (raw, c, a, b)
            checked += 1
    assert checked > 400


def shuffle(e, rng):
    """The same expression with sums and products reassociated and reordered."""
    if not e.args:
        return e
    args = [shuffle(a, rng) for a in e.args]
    if isinstance(e, (Add, Mul)):
        rng.shuffle(args)
        if len(args) >= 3 and rng.random() < 0.5:
            k = rng.randint(1, len(args) - 1)
            args = [type(e)(*args[:k]), *args[k:]]
    return E.rebuild(e, args)


def test_canonical_form_ignores_order_and_grouping(rng):
    for raw, c in random_canon(rng, 300, syms=(x, y)):
        assert canon(shuffle(raw, rng)) == c


def test_polynomial_identities_by_expand():
    assert expand((x + y) ** 3) == expand((x + y) * (x + y) * (x + y))
    assert expand((x - 1) * (x**2 + x + 1)) == x**3 - 1
    assert equal((x**2 - 1) / (x - 1), x + 1)
    assert equal(1 / (x * (x + 1)), 1 / x - 1 / (x + 1))
    assert not equal(1 / (x * (x + 1)), 1 / x + 1 / (x + 1))


def test_printing_round_trip(rng):
    for _, c in random_canon(rng, 300, syms=(x, y)):
        s = str(c)
        assert parse(s.replace("I", "i")) == c, s


def test_subs_and_free_symbols():
    e = x**2 + y
    assert subs(e, {x: Num(3)}) == y + 9
    assert E.free_symbols(e) == {x, y}


def test_zero_division():
    with pytest.raises(ZeroDivisionError):
        Num(0) ** -1
