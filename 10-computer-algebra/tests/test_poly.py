import random
from fractions import Fraction

import pytest

from cas.poly import Poly, ext_gcd, factor, pgcd, rational_roots, rational_roots_by_divisors, resultant, squarefree
from cas.testing import rand_poly_coeffs

sp = pytest.importorskip("sympy")
from oracle import poly_to_sympy  # noqa: E402


def rp(rng, deg):
    return Poly(rand_poly_coeffs(rng, deg))


def test_division_identity(rng):
    for _ in range(200):
        a, b = rp(rng, rng.randint(0, 7)), rp(rng, rng.randint(0, 4))
        q, r = a.divmod(b)
        assert q * b + r == a and r.deg < b.deg


def test_gcd_and_bezout(rng):
    for _ in range(200):
        g = rp(rng, rng.randint(0, 3))
        a, b = rp(rng, rng.randint(0, 4)) * g, rp(rng, rng.randint(0, 4)) * g
        d, s, t = ext_gcd(a, b)
        assert s * a + t * b == d
        assert not a % d and not b % d
        assert d == pgcd(a, b) and not d % g.monic()
        assert d.c == [Fraction(c) for c in poly_to_sympy(d).monic().all_coeffs()[::-1]] or d == Poly([1])


def test_squarefree(rng):
    for _ in range(100):
        f = Poly([1])
        for m in range(1, 4):
            f = f * rp(rng, rng.randint(0, 2)) ** m
        lc, parts = squarefree(f)
        prod = Poly([lc])
        for i, a in enumerate(parts, start=1):
            prod = prod * a**i
            assert pgcd(a, a.diff()).deg == 0  # square-free
        assert prod == f


def test_rational_roots():
    f = Poly([-6, 11, -6, 1])  # (x−1)(x−2)(x−3)
    assert rational_roots(f) == [1, 2, 3]
    g = Poly([-1, 0, 4]) * Poly([2, 3])  # (4x²−1)(3x+2)
    assert rational_roots(g) == [Fraction(-2, 3), Fraction(-1, 2), Fraction(1, 2)]
    assert rational_roots(Poly([1, 0, 1])) == []
    for f in (f, g, Poly([1, 0, 1])):
        assert rational_roots(f) == rational_roots_by_divisors(f)


def _canon_factor_list(const, facs):
    return sorted((tuple(p.primitive()[1].c), m) for p, m in facs)


def test_factor_matches_sympy(rng):
    X = sp.Symbol("x")
    for _ in range(60):
        f = Poly([1])
        for _ in range(rng.randint(1, 3)):
            f = f * rp(rng, rng.randint(1, 3)) ** rng.randint(1, 2)
        const, facs = factor(f)
        prod = Poly([const])
        for p, m in facs:
            prod = prod * p**m
        assert prod == f
        c, ref = sp.factor_list(poly_to_sympy(f).as_expr(), X)
        theirs = sorted((tuple(Fraction(int(v)) for v in sp.Poly(p, X).all_coeffs()[::-1]), m)
                        for p, m in ref)
        ours = [(tuple(p.primitive()[1].c), m) for p, m in facs]
        # sympy's primitive parts may differ in sign
        norm = lambda L: sorted((tuple(v * (1 if c[-1] > 0 else -1) for v in c), m) for c, m in L)  # noqa: E731
        assert norm(ours) == norm(theirs), (f, facs, ref)


def test_kronecker_finds_quadratic_factors():
    f = Poly([1, 0, 1]) * Poly([2, 1, 1])  # (x²+1)(x²+x+2), no rational roots
    const, facs = factor(f)
    assert sorted(p.deg for p, _ in facs) == [2, 2]
    assert len(factor(Poly([4, 0, 0, 0, 1]))[1]) == 2  # x⁴ + 4 = (x²+2x+2)(x²−2x+2)
    assert len(factor(Poly([1, 0, 0, 0, 1]))[1]) == 1  # x⁴ + 1 is irreducible over ℚ


def test_resultant(rng):
    """Against the determinant of the Sylvester matrix. (sympy.resultant itself disagrees with that determinant in
    sign for some degree pairs, e.g. res(3x + 6, −5x³ − 5x² + 4x − 6) = 162 by the determinant, −162 from it.)"""
    from sympy.polys.subresultants_qq_zz import sylvester

    X = sp.Symbol("x")
    for _ in range(50):
        a, b = rp(rng, rng.randint(1, 4)), rp(rng, rng.randint(1, 4))
        det = sylvester(poly_to_sympy(a).as_expr(), poly_to_sympy(b).as_expr(), X, 1).det()
        assert resultant(a, b) == Fraction(str(det))


def test_zassenhaus_agrees_with_kronecker(rng):
    for _ in range(60):
        f = Poly([1])
        for _ in range(rng.randint(1, 3)):
            f = f * rp(rng, rng.randint(1, 3))
        if f.deg > 6:
            continue
        assert factor(f) == factor(f, method="kronecker")


def test_zassenhaus_large():
    from cas.zassenhaus import zassenhaus

    x12 = [-1] + [0] * 11 + [1]
    assert len(zassenhaus(x12)) == 6  # the cyclotomic factors of x¹² − 1
    swinnerton_dyer = Poly([1, 0, -10, 0, 1])  # x⁴ − 10x² + 1, irreducible but splits mod every prime
    assert len(factor(swinnerton_dyer)[1]) == 1
