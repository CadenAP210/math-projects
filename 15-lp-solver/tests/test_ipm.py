import numpy as np
import pytest
from scipy.optimize import linprog

from lp import ipm
from lp.certify import certify_optimal
from lp.linalg import cho_solve, cholesky
from lp.problems import klee_minty, random_lp, stigler
from lp.solve import solve_lp


@pytest.mark.parametrize("n", [1, 5, 47, 48, 49, 130])
def test_blocked_cholesky(n):
    rng = np.random.default_rng(n)
    B = rng.standard_normal((n, n))
    M = B @ B.T + n * np.eye(n)
    L, fixed = cholesky(M)
    assert fixed == 0
    assert np.allclose(L @ L.T, M)
    assert np.allclose(L, np.linalg.cholesky(M))
    rhs = rng.standard_normal(n)
    assert np.allclose(cho_solve(L, rhs), np.linalg.solve(M, rhs))


def test_cholesky_replaces_tiny_pivots():
    # Rank one: the second pivot is (numerically) zero and must not blow up the solve.
    M = np.outer([1.0, 2.0], [1.0, 2.0])
    L, fixed = cholesky(M)
    assert fixed == 1
    x = cho_solve(L, np.array([1.0, 2.0]))
    assert np.isfinite(x).all() and abs(x[1]) < 1e-60


@pytest.mark.parametrize("seed", range(40))
def test_random_lps_match_highs_with_certificates(seed):
    rng = np.random.default_rng(seed)
    m = int(rng.integers(3, 60))
    n = m + int(rng.integers(1, 60))
    A, b, c = random_lp(m, n, seed)
    r = ipm.solve(A, b, c)
    ref = linprog(c, A_eq=A, b_eq=b, bounds=(0, None), method="highs")
    assert r.status == "optimal"
    assert abs(r.objective - ref.fun) <= 1e-7 * (1 + abs(ref.fun))
    assert certify_optimal(A, b, c, r.x, r.y).valid


def test_duality_gap_goes_to_zero_on_stigler():
    lp, _ = stigler()
    std, _ = lp.to_standard(exact=False)
    r = ipm.solve(std.A, std.b, std.c)
    assert r.status == "optimal"
    gaps = [h.gap for h in r.history]
    assert gaps[-1] < 1e-9 and gaps[0] > 1e-2
    assert certify_optimal(std.A, std.b, std.c, r.x, r.y).valid


def test_klee_minty_iterations_grow_slowly():
    its = []
    for n in (2, 4, 8, 12):
        std, _ = klee_minty(n).to_standard(exact=False)
        r = ipm.solve(std.A, std.b, std.c)
        assert r.status == "optimal"
        assert abs(-r.objective - 5**n) < 1e-6 * 5**n
        its.append(r.iterations)
    assert max(its) <= 20


def test_upper_bounds():
    A = np.array([[1.0, 1, 1]])
    r = ipm.solve(A, np.array([2.0]), np.array([-3.0, -2, -1]), u=np.ones(3))
    assert r.status == "optimal" and abs(r.objective + 5) < 1e-7
    assert np.allclose(r.x, [1, 1, 0], atol=1e-6)


@pytest.mark.parametrize(
    "A,b,c,status",
    [
        ([[1.0, 1], [1, 1]], [1.0, 2], [1.0, 1], "infeasible"),
        ([[1.0, 1, 1], [1, -1, 0]], [-1.0, 3], [0.0, 0, 1], "infeasible"),
        ([[1.0, -1]], [1.0], [-1.0, 0], "unbounded"),
        ([[1.0, -1, 0], [0, 1, -1]], [1.0, 1], [0.0, 0, -1], "unbounded"),
    ],
)
def test_failure_certificates(A, b, c, status):
    r = solve_lp(np.array(A), np.array(b), np.array(c), method="ipm")
    assert r.status == status
    assert r.certificate.valid
