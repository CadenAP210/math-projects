import numpy as np
import pytest
import scipy.sparse as sp

from fem import adaptive as A
from fem import geometry as G
from fem import mesh as M
from fem import poisson as P
from fem.sparse import CSR, cg

pi = np.pi


def sine(x, y):
    return np.sin(pi * x) * np.sin(pi * y)


def sine_grad(x, y):
    return pi * np.cos(pi * x) * np.sin(pi * y), pi * np.sin(pi * x) * np.cos(pi * y)


def sine_f(x, y):
    return 2 * pi**2 * sine(x, y)


def test_single_triangle_by_hand():
    # Right triangle (0,0), (1,0), (0,1): ∇λ = (−1,−1), (1,0), (0,1), area ½.
    K = P.local_stiffness([[0, 0], [1, 0], [0, 1]])
    assert np.allclose(K, 0.5 * np.array([[2, -1, -1], [-1, 1, 0], [-1, 0, 1]]))


def test_single_triangle_invariances():
    tri = np.array([[0.3, -0.2], [2.0, 0.4], [0.9, 1.7]])
    K = P.local_stiffness(tri)
    assert np.allclose(K, K.T)
    assert np.allclose(K.sum(1), 0)  # constants have no energy
    assert np.all(np.linalg.eigvalsh(K) > -1e-12)
    # Listing the vertices clockwise permutes rows and columns but gives the same matrix entries.
    Kc = P.local_stiffness(tri[[0, 2, 1]])
    assert np.allclose(Kc, K[np.ix_([0, 2, 1], [0, 2, 1])])
    # Moving, rotating and scaling the triangle leaves K unchanged (in 2-D it's scale-free).
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    assert np.allclose(P.local_stiffness(3.0 * tri @ R.T + [5, -2]), K)
    # Cotangent formula: K_ij = −½ cot(angle opposite edge ij).
    a, b, c = tri
    ang_c = np.arccos(np.dot(a - c, b - c) / np.linalg.norm(a - c) / np.linalg.norm(b - c))
    assert K[0, 1] == pytest.approx(-0.5 / np.tan(ang_c))


def test_csr_matches_scipy():
    rng = np.random.default_rng(3)
    r, c = rng.integers(0, 40, 500), rng.integers(0, 30, 500)
    v = rng.standard_normal(500)
    A = CSR.from_triplets(r, c, v, (40, 30))
    S = sp.coo_matrix((v, (r, c)), shape=(40, 30)).tocsr()
    x = rng.standard_normal(30)
    assert np.allclose(A @ x, S @ x)
    assert np.allclose(A.toarray(), S.toarray())
    keep_r, keep_c = rng.random(40) < 0.6, rng.random(30) < 0.5
    assert np.allclose(A.submatrix(keep_r, keep_c).toarray(), S.toarray()[np.ix_(keep_r, keep_c)])


def test_cg_solves_spd_systems():
    rng = np.random.default_rng(4)
    Q = rng.standard_normal((60, 60))
    Adense = Q @ Q.T + 60 * np.eye(60)
    r, c = np.nonzero(Adense)
    A = CSR.from_triplets(r, c, Adense[r, c], (60, 60))
    b = rng.standard_normal(60)
    for pre in (False, True):
        res = cg(A, b, tol=1e-12, precondition=pre)
        assert res.converged
        assert np.allclose(res.x, np.linalg.solve(Adense, b), atol=1e-9)
    # In exact arithmetic CG finishes in at most n steps.
    assert cg(A, b, tol=1e-10).iterations <= 60


def test_global_stiffness_is_symmetric_singular_and_semidefinite():
    m = G.mesh_domain(G.l_shape(), 0.3)
    K, _ = P.assemble(m)
    assert K.is_symmetric()
    assert np.allclose(K @ np.ones(m.n_nodes), 0)
    w = np.linalg.eigvalsh(K.toarray())
    assert w[0] == pytest.approx(0, abs=1e-10) and w[1] > 1e-3


def test_load_vector_integrates_f():
    m = G.mesh_domain(G.unit_square(), 0.2)
    _, F = P.assemble(m, lambda x, y: 1 + x * y)
    assert F.sum() == pytest.approx(1.25, rel=1e-12)  # ∫∫ (1 + xy) over the unit square


def test_patch_test_reproduces_linear_solutions_exactly():
    m = G.mesh_domain(G.l_shape(), 0.25)
    rng = np.random.default_rng(5)
    inner = np.setdiff1d(np.arange(m.n_nodes), m.boundary_nodes())
    m.nodes[inner] += rng.uniform(-0.03, 0.03, (len(inner), 2))  # distort the mesh
    u = lambda x, y: 1 + 2 * x - 3 * y
    s = P.solve(m, None, g=u)
    assert np.abs(s.u - u(*m.nodes.T)).max() < 1e-9


def test_mixed_boundary_conditions():
    # u = x on [0,1]²: u = 0 at x = 0 and u = 1 at x = 1, natural (zero flux) on top and bottom.
    m = G.mesh_domain(G.unit_square(), 0.15)
    s = P.solve(m, None, g=lambda x, y: x, dirichlet_tags=[1, 3])
    assert np.abs(s.u - m.nodes[:, 0]).max() < 1e-9


def test_manufactured_solution_converges_at_the_predicted_rates():
    m = G.mesh_domain(G.unit_square(), 0.25)
    hs, l2, h1 = [], [], []
    for _ in range(5):
        s = P.solve(m, sine_f)
        e = P.errors(m, s.u, sine, sine_grad)
        hs.append(m.h()), l2.append(e[0]), h1.append(e[1])
        m = M.refine_uniform(m)
    s2 = np.polyfit(np.log(hs[1:]), np.log(l2[1:]), 1)[0]
    s1 = np.polyfit(np.log(hs[1:]), np.log(h1[1:]), 1)[0]
    assert s2 == pytest.approx(2.0, abs=0.05)
    assert s1 == pytest.approx(1.0, abs=0.05)


def test_quadrature_is_exact_to_degree_five():
    m = G.mesh_domain(G.unit_square(), 0.3)
    X = P.quad_points(m)
    A = m.areas()
    val = np.sum(A[:, None] * P.QUAD_W * X[..., 0] ** 3 * X[..., 1] ** 2)
    assert val == pytest.approx(1 / 12, rel=1e-12)


def test_corner_solution_is_harmonic_and_vanishes_on_the_corner_sides():
    x, y = np.array([0.3, 0.0, 0.0, 0.7]), np.array([0.0, -0.4, 0.5, 0.2])
    assert np.allclose(A.corner_exact(x[:2], y[:2]), 0)
    # Finite-difference Laplacian and gradient.
    h = 1e-4
    for px, py in [(-0.5, 0.3), (0.2, 0.6), (-0.3, -0.7)]:
        lap = (A.corner_exact(px + h, py) + A.corner_exact(px - h, py) + A.corner_exact(px, py + h)
               + A.corner_exact(px, py - h) - 4 * A.corner_exact(px, py)) / h**2
        assert abs(lap) < 1e-5
        gx, gy = A.corner_grad(px, py)
        assert gx == pytest.approx((A.corner_exact(px + h, py) - A.corner_exact(px - h, py)) / (2 * h), rel=1e-6)
        assert gy == pytest.approx((A.corner_exact(px, py + h) - A.corner_exact(px, py - h)) / (2 * h), rel=1e-6)


def test_dorfler_marks_the_fewest_that_carry_theta():
    eta = np.array([0.1, 3.0, 0.2, 2.0, 1.0])
    marked = A.dorfler(eta, 0.6)  # squares sum to 14.05; the largest alone carries 9, which is 64%
    assert set(marked.tolist()) == {1}
    assert set(A.dorfler(eta, 0.8).tolist()) == {1, 3}


def test_adaptive_beats_uniform_on_the_l_shape():
    ad = A.adaptive(max_dofs=6000)
    un = A.uniform(max_dofs=6000)
    ra = A.rate([s.dofs for s in ad[4:]], [s.err_h1 for s in ad[4:]])
    ru = A.rate([s.dofs for s in un[1:]], [s.err_h1 for s in un[1:]])
    assert ra == pytest.approx(-0.5, abs=0.06)  # optimal for P1
    assert ru == pytest.approx(-1 / 3, abs=0.05)  # limited by the corner singularity
    # At the same number of unknowns, adaptive is clearly more accurate.
    n = un[-1].dofs
    e_ad = np.interp(np.log(n), np.log([s.dofs for s in ad]), np.log([s.err_h1 for s in ad]))
    assert np.exp(e_ad) < 0.6 * un[-1].err_h1
    # And the estimator tracks the true error within a steady factor (reliability and efficiency).
    ratio = np.array([s.estimate / s.err_h1 for s in ad])
    assert ratio.min() > 1 and ratio.max() < 5 and ratio[4:].std() < 0.2


def test_estimator_concentrates_at_the_corner():
    ad = A.adaptive(max_dofs=3000)
    m = ad[-1].mesh
    c = m.nodes[m.elems].mean(1)
    r = np.hypot(c[:, 0], c[:, 1])
    assert m.diameters()[r < 0.05].max() < 0.4 * m.diameters()[r > 0.8].min()
    assert m.diameters()[r < 0.01].max() < 0.15 * m.diameters()[r > 0.8].min()
