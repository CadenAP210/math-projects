import random
from fractions import Fraction

import pytest

from cas.expr import Sym, evalf, symbols
from cas.groebner import groebner, solve_system
from cas.integrate import poly_roots
from cas.parse import parse
from cas.poly import Poly
from cas.solve import cbrt_rational, solve_poly, sqrt_rational
from cas.testing import rand_poly_coeffs

sp = pytest.importorskip("sympy")
from oracle import to_sympy  # noqa: E402

x, y, z = symbols("x y z")


def _match(found, want):
    want = list(want)
    for f in found:
        k = min(range(len(want)), key=lambda i: abs(want[i] - f))
        assert abs(want[k] - f) < 1e-7 * (1 + abs(f)), (found, want)
        want.pop(k)


def test_radicals_simplify():
    assert str(sqrt_rational(8)) == "2*sqrt(2)"
    assert str(sqrt_rational(-4)) == "2*I"
    assert str(sqrt_rational(Fraction(1, 3))) == "(1/3)*sqrt(3)"
    assert str(cbrt_rational(-16)) == "-2*2^(1/3)"


@pytest.mark.parametrize("deg", [1, 2, 3, 4])
def test_every_root_is_a_root(deg, rng):
    for _ in range(40):
        f = Poly(rand_poly_coeffs(rng, deg, -9, 9))
        roots, _ = solve_poly(f)
        vals = [complex(evalf(r)) for r, m in roots for _ in range(m)]
        assert len(vals) == deg
        _match(vals, poly_roots(f))


def test_casus_irreducibilis():
    f = Poly([1, -3, 0, 1])  # three real roots, irreducible over ℚ
    roots, _ = solve_poly(f)
    vals = [complex(evalf(r)) for r, _ in roots]
    assert all(abs(v.imag) < 1e-12 for v in vals)
    assert all(abs(f(v)) < 1e-12 for v in vals)


def test_high_degree_that_factors():
    f = Poly([-1, 0, 0, 0, 0, 0, 1])  # x⁶ − 1
    roots, _ = solve_poly(f)
    assert len(roots) == 6
    roots, _ = solve_poly(Poly([1, 1, 0, 0, 0, 1]))  # x⁵ + x + 1 = (x² + x + 1)(x³ − x² + 1)
    assert len(roots) == 5


def test_irreducible_quintic_is_refused():
    with pytest.raises(ValueError, match="Abel"):
        solve_poly(Poly([-2, 0, 0, 0, -4, 1]))  # x⁵ − 4x⁴ − 2 is irreducible (Eisenstein at 2)


def _sympy_basis(polys, gens, order):
    G = sp.groebner([to_sympy(p) for p in polys], *[sp.Symbol(g.name) for g in gens], order=order, domain="QQ")
    return sorted(sp.srepr(sp.Poly(g, *[sp.Symbol(v.name) for v in gens]).monic().as_expr()) for g in G.exprs)


@pytest.mark.parametrize("order", ["lex", "grlex", "grevlex"])
def test_groebner_matches_sympy(order, rng):
    for _ in range(25):
        polys = []
        for _ in range(rng.randint(2, 3)):
            terms = []
            for _ in range(rng.randint(2, 4)):
                terms.append(f"{rng.randint(-4, 4)}*x^{rng.randint(0, 2)}*y^{rng.randint(0, 2)}*z^{rng.randint(0, 1)}")
            polys.append(parse(" + ".join(terms)))
        if all(p == 0 for p in polys):
            continue
        ours, _ = groebner(polys, [x, y, z], order)
        mine = sorted(sp.srepr(sp.Poly(to_sympy(g), sp.Symbol("x"), sp.Symbol("y"), sp.Symbol("z")).monic().as_expr())
                      for g in ours if g != 0)
        assert mine == _sympy_basis([p for p in polys if p != 0], [x, y, z], order)


def test_solve_systems():
    _, sols, exact, _ = solve_system([parse("x^2+y^2-1"), parse("x-y")], [x, y])
    assert exact and len(sols) == 2
    _, sols, _, _ = solve_system([parse(s) for s in ["x+y+z-6", "xy+yz+zx-11", "xyz-6"]], [x, y, z])
    assert sorted(tuple(int(str(s[v])) for v in (x, y, z)) for s in sols) == sorted(
        __import__("itertools").permutations([1, 2, 3]))
    _, sols, _, notes = solve_system([parse("x^2-y"), parse("xy-1"), x], [x, y])
    assert sols == [] and "no common solution" in notes[0]
    _, sols, _, notes = solve_system([parse("x-y^2")], [x, y])
    assert sols is None


def test_system_solutions_satisfy_equations():
    eqs = [parse("x^2+y^2-4"), parse("xy-1")]
    _, sols, exact, _ = solve_system(eqs, [x, y])
    assert len(sols) == 4
    for s in sols:
        for e in eqs:
            assert abs(evalf(e, {"x": evalf(s[x]), "y": evalf(s[y])})) < 1e-10
