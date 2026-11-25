import numpy as np
import pytest
from scipy.optimize import linprog

from lp import geometry
from lp.model import GeneralLP
from lp.parse import ParseError, parse
from lp.simplex import solve
from lp.svm import train
from lp.transport import TransportOperator, certify_transport, solve_transport


def test_transport_operator_normal_matrix():
    rng = np.random.default_rng(0)
    op = TransportOperator(4, 5)
    d = rng.random(20)
    A = op.dense()
    assert np.allclose(op.normal(d), (A * d) @ A.T)
    x = rng.random(20)
    y = rng.random(8)
    assert np.allclose(op.matvec(x), A @ x)
    assert np.allclose(op.rmatvec(y), A.T @ y)


@pytest.mark.parametrize("seed", range(5))
def test_transport_matches_highs(seed):
    rng = np.random.default_rng(seed)
    m, n = 15, 12
    a = rng.random(m); a /= a.sum()
    b = rng.random(n); b /= b.sum()
    C = rng.random((m, n))
    res = solve_transport(a, b, C)
    A = TransportOperator(m, n).dense()
    ref = linprog(C.ravel(), A_eq=A, b_eq=np.concatenate([a, b[:-1]]), bounds=(0, None))
    assert abs(res.cost - ref.fun) < 1e-8
    assert certify_transport(a, b, C, res.plan, res.phi, res.psi)["valid"]


def test_svm_matches_libsvm():
    from sklearn.datasets import load_breast_cancer
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    X, y = load_breast_cancer(return_X_y=True)
    X = StandardScaler().fit_transform(X)[:200]
    y = np.where(y[:200] == 1, 1, -1)
    for kind in ("linear", "rbf"):
        m = train(X, y, C=1.0, kind=kind, gamma=1 / 30)
        s = SVC(C=1.0, kernel=kind, gamma=1 / 30, tol=1e-10).fit(X, y)
        assert m.status == "optimal"
        assert np.abs(m.decision(X) - s.decision_function(X)).max() < 1e-3
        assert abs(m.bias - s.intercept_[0]) < 1e-3


def test_svm_margin_points_have_unit_margin():
    rng = np.random.default_rng(3)
    X = np.vstack([rng.normal([0.3, 0.3], 0.1, (20, 2)), rng.normal([0.7, 0.7], 0.1, (20, 2))])
    y = np.r_[-np.ones(20), np.ones(20)]
    m = train(X, y, C=10, kind="linear")
    f = m.decision(X)
    assert np.allclose(y[m.on_margin] * f[m.on_margin], 1, atol=1e-5)


@pytest.mark.parametrize("key", list(geometry.SPECIMENS))
def test_specimen_polytopes(key):
    sp = geometry.SPECIMENS[key]()
    P = geometry.polytope(sp.G, sp.h)
    faces = sum(1 for f in P.faces if f)
    assert len(P.vertices) - len(P.edges) + faces == 2  # Euler
    cp, _ = geometry.central_path(sp.G, sp.h, sp.objective)
    std, rec = geometry.as_general(sp.G, sp.h, sp.objective).to_standard(exact=True)
    r = solve(std.A, std.b, std.c)
    opt = np.array([float(v) for v in rec.x(r.x)])
    # The central path ends at the simplex optimum.
    assert np.linalg.norm(cp[-1] - opt) < 1e-4 * (1 + np.linalg.norm(opt))
    assert np.all(np.asarray(sp.G) @ cp[1:].T < np.asarray(sp.h)[:, None])


def test_parse_reads_bounds_and_fractions():
    lp, rows = parse("max 3/4x + 0.5 y\nsubject to\nx + y <= 1/3\n-1 <= y <= 2\nx free")
    assert lp.maximize and lp.names == ["x", "y"]
    assert lp.c == [0.75, 0.5]
    assert rows == ["x + y <= 1/3", "-1 <= y", "y <= 2"]
    assert lp.lo[0] == -float("inf") and lp.lo[1] == -float("inf")


@pytest.mark.parametrize("bad", ["", "x + y", "max x +\nx <= 1", "max x\nx <= 1 <= 2 <= 3", "max x\n1 <= 0"])
def test_parse_errors(bad):
    with pytest.raises(ParseError):
        parse(bad)


def test_general_form_conversion_roundtrip():
    # max x − y  s.t.  x + y ≤ 4, x − y ≥ −2, −1 ≤ x ≤ 3, y free.
    g = GeneralLP(c=[1, -1], A=[[1, 1], [1, -1]], senses=["<=", ">="], b=[4, -2], lo=[-1, -float("inf")], hi=[3, float("inf")], maximize=True)
    std, rec = g.to_standard(exact=True)
    r = solve(std.A, std.b, std.c)
    ref = linprog([-1, 1], A_ub=[[1, 1], [-1, 1]], b_ub=[4, 2], bounds=[(-1, 3), (None, None)])
    assert r.status == ("unbounded" if ref.status == 3 else "optimal")
    if r.status == "optimal":
        assert abs(float(rec.objective(r.objective)) + ref.fun) < 1e-12
