import cmath
import math
import random

import pytest

from cas.diff import Steps, diff
from cas.expr import Num, Sym, canon, equal, evalf, fn, symbols
from cas.integrate import apart, integrate
from cas.parse import parse
from cas.series import taylor
from cas.testing import rand_expr, rand_poly_coeffs
from cas.poly import Poly
from cas.rational import poly_to_expr

x = Sym("x")


def ok(v):
    return v is not None and math.isfinite(v.real) and math.isfinite(v.imag) and abs(v) < 1e6


def ev(e, t):
    try:
        return evalf(e, {"x": t})
    except (ZeroDivisionError, OverflowError, ValueError):
        return None


def test_rules():
    assert diff(x**3, x) == 3 * x**2
    assert diff(fn("sin", x**2), x) == 2 * x * fn("cos", x**2)
    assert equal(diff(x / (x + 1), x), 1 / (x + 1) ** 2)
    assert diff(fn("exp", 2 * x), x) == 2 * fn("exp", 2 * x)
    assert diff(fn("log", x), x) == 1 / x
    assert diff(Num(5), x) == 0
    st = Steps()
    diff(fn("sin", x) * x, x, st)
    assert "product" in [r for r, _, _ in st.items]


def test_derivative_against_finite_differences(rng):
    """The property test from the brief: d/dx at random points equals a central difference."""
    checked = 0
    tries = 0
    while checked < 1000:
        tries += 1
        try:
            e = canon(rand_expr(rng, 3, (x,), roots=False))
            d = diff(e, x)
        except ZeroDivisionError:
            continue
        t = complex(rng.uniform(-2, 2), rng.uniform(-0.5, 0.5))
        h = 1e-5
        f1, f2, dv = ev(e, t + h), ev(e, t - h), ev(d, t)
        if not (ok(f1) and ok(f2) and ok(dv)) or abs(dv) > 1e4:
            continue
        num = (f1 - f2) / (2 * h)
        assert abs(num - dv) <= 1e-4 * (1 + abs(dv)), (e, d, t, num, dv)
        checked += 1
    assert tries < 3000


def _check_integral(f, res, pts=(0.3 + 0.2j, 1.7 - 0.4j, -2.2 + 0.1j)):
    for t in pts:
        h = 1e-6
        num = (res.evalf(x, t + h) - res.evalf(x, t - h)) / (2 * h)
        assert abs(num - evalf(f, {x: t})) < 1e-5 * (1 + abs(num)), (f, res, t)


def test_integrals_known():
    cases = {
        "1/(x^2+1)": "atan(x)",
        "(3x^2+1)/(x^3+x+5)": "log(x^3 + x + 5)",
        "1/x": "log(x)",
        "1/(x-1)^2": "-1/(x - 1)",
    }
    for s, want in cases.items():
        assert str(integrate(parse(s), x).expr) == want


def test_integrals_exactly_by_differentiation(rng):
    """Closed-form results differentiate back to the integrand exactly."""
    n = 0
    while n < 150:
        num = Poly(rand_poly_coeffs(rng, rng.randint(0, 4)))
        den = Poly([1])
        for _ in range(rng.randint(1, 3)):
            den = den * Poly(rand_poly_coeffs(rng, rng.randint(1, 2), -3, 3)) ** rng.randint(1, 2)
        f = canon(poly_to_expr(num, x) / poly_to_expr(den, x))
        res = integrate(f, x)
        assert equal(res.derivative(x), f), (f, res.expr)
        n += 1


def test_root_sums_for_irreducible_cubics():
    f = parse("1/(x^3+x+1)")
    res = integrate(f, x)
    assert res.expr == 0 and len(res.rootsums) == 1
    _check_integral(f, res)
    assert equal(res.derivative(x), f)


def test_apart_reassembles(rng):
    for _ in range(100):
        num = Poly(rand_poly_coeffs(rng, rng.randint(0, 5)))
        den = Poly([1])
        for _ in range(rng.randint(1, 3)):
            den = den * Poly(rand_poly_coeffs(rng, rng.randint(1, 2), -3, 3)) ** rng.randint(1, 3)
        f = canon(poly_to_expr(num, x) / poly_to_expr(den, x))
        assert equal(apart(f, x), f)


def test_series_coefficients():
    assert [str(c) for c in taylor(parse("exp(x)"), x, 0, 5)] == ["1", "1", "1/2", "1/6", "1/24", "1/120"]
    assert [str(c) for c in taylor(parse("tan(x)"), x, 0, 7)] == ["0", "1", "0", "1/3", "0", "2/15", "0", "17/315"]
    assert [str(c) for c in taylor(parse("1/(1-x)^2"), x, 0, 4)] == ["1", "2", "3", "4", "5"]
    cs = taylor(parse("log(x)"), x, 2, 3)
    assert str(cs[0]) == "log(2)" and str(cs[1]) == "1/2"


def test_series_matches_function_numerically(rng):
    for s in ["exp(sin(x))", "sqrt(1+x)", "atan(x)/(1+x)", "log(1+x^2)", "cos(x)^3", "(1+x)^(1/3)"]:
        e = parse(s)
        cs = taylor(e, x, 0, 12)
        t = 0.1
        approx = sum(complex(evalf(c)) * t**k for k, c in enumerate(cs))
        assert abs(approx - evalf(e, {x: t})) < 1e-11, s


def test_series_rejects_poles():
    with pytest.raises(ValueError):
        taylor(parse("1/x"), x, 0, 3)
