from fractions import Fraction

import numpy as np
import pytest
from scipy.optimize import linprog

from lp import simplex
from lp.certify import certify_infeasible, certify_optimal, certify_unbounded
from lp.model import as_exact
from lp.problems import beale, klee_minty, random_lp, stigler, transport_lp


@pytest.mark.parametrize("rule", simplex.RULES)
def test_stigler_exact_certificate(rule):
    lp, _ = stigler()
    std, rec = lp.to_standard(exact=True)
    r = simplex.solve(std.A, std.b, std.c, rule=rule)
    assert r.status == "optimal"
    cert = certify_optimal(std.A, std.b, std.c, r.x, r.y)
    assert cert.valid and cert.exact
    # The well-known answer: $39.66 a year at 1939 prices.
    assert abs(float(r.objective) * 365 - 39.6617) < 1e-4
    ref = linprog(np.ones(77), A_ub=-np.array(lp.A, dtype=float), b_ub=-np.array(lp.b, dtype=float))
    assert abs(float(r.objective) - ref.fun) < 1e-12


def test_transport_matches_gams_trnsport():
    std, rec = transport_lp().to_standard(exact=True)
    r = simplex.solve(std.A, std.b, std.c, rule="bland")
    assert r.objective == Fraction(6147, 40)  # 153.675 thousand dollars, the GAMS trnsport optimum
    assert certify_optimal(std.A, std.b, std.c, r.x, r.y).valid


@pytest.mark.parametrize("n", range(1, 9))
def test_klee_minty_dantzig_visits_every_vertex(n):
    std, rec = klee_minty(n).to_standard(exact=True)
    r = simplex.solve(std.A, std.b, std.c, rule="dantzig", record_path=True)
    assert r.n_pivots == 2**n - 1
    assert rec.objective(r.objective) == 5**n
    # Every vertex visited is distinct: the path is a Hamiltonian walk on the cube's corners.
    assert len({tuple(p) for p in r.path}) == 2**n
    assert certify_optimal(std.A, std.b, std.c, r.x, r.y).valid


def test_klee_minty_bland_count_recurrence():
    counts = []
    for n in range(1, 9):
        std, _ = klee_minty(n).to_standard(exact=True)
        counts.append(simplex.solve(std.A, std.b, std.c, rule="bland").n_pivots)
    assert all(counts[k] == counts[k - 1] + counts[k - 2] + 1 for k in range(2, len(counts)))


def test_beale_cycles_without_bland():
    std, _ = beale().to_standard(exact=True)
    assert simplex.solve(std.A, std.b, std.c, rule="dantzig").status == "cycling"
    r = simplex.solve(std.A, std.b, std.c, rule="bland")
    assert r.status == "optimal" and r.objective == Fraction(-5, 4)
    assert certify_optimal(std.A, std.b, std.c, r.x, r.y).valid


@pytest.mark.parametrize("seed", range(15))
def test_random_lp_matches_highs(seed):
    A, b, c = random_lp(12, 25, seed)
    ref = linprog(c, A_eq=A, b_eq=b, bounds=(0, None), method="highs")
    for rule in simplex.RULES:
        r = simplex.solve(A, b, c, rule=rule)
        assert r.status == "optimal"
        assert abs(r.objective - ref.fun) <= 1e-8 * (1 + abs(ref.fun))
        assert certify_optimal(A, b, c, r.x, r.y).valid


def test_infeasible_gives_farkas_certificate():
    A = as_exact([[1, 1, 1], [1, -1, 0]])
    b = as_exact([-1, 3])
    c = as_exact([0, 0, 1])
    r = simplex.solve(A, b, c)
    assert r.status == "infeasible"
    assert certify_infeasible(A, b, r.y).valid


def test_unbounded_gives_ray():
    A = as_exact([[1, -1, 0], [0, 1, -1]])
    b = as_exact([1, 1])
    c = as_exact([0, 0, -1])
    r = simplex.solve(A, b, c)
    assert r.status == "unbounded"
    assert certify_unbounded(A, b, c, r.x, r.ray).valid


def test_redundant_equality_row():
    # The second row is twice the first: phase I leaves an artificial at zero and flags the row.
    A = as_exact([[1, 1, 1], [2, 2, 2]])
    b = as_exact([4, 8])
    c = as_exact([1, 2, 3])
    r = simplex.solve(A, b, c)
    assert r.status == "optimal" and r.objective == 4
    assert certify_optimal(A, b, c, r.x, r.y).valid


def test_certificate_rejects_wrong_answers():
    lp, _ = stigler()
    std, _ = lp.to_standard(exact=True)
    r = simplex.solve(std.A, std.b, std.c)
    assert not certify_optimal(std.A, std.b, std.c, r.x * Fraction(11, 10), r.y).valid
    assert not certify_optimal(std.A, std.b, std.c, r.x, r.y * Fraction(11, 10)).valid
