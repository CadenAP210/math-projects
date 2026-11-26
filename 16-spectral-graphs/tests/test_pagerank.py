import networkx as nx
import numpy as np

from spectral import graph as G
from spectral import pagerank as P


def _nx_pagerank(g, alpha=0.85):
    h = nx.DiGraph() if g.directed else nx.Graph()
    h.add_nodes_from(range(g.n))
    h.add_edges_from(g.edges().tolist())
    r = nx.pagerank(h, alpha=alpha, tol=1e-14, max_iter=2000)
    return np.array([r[i] for i in range(g.n)])


def test_matches_networkx_and_dense_solution():
    for name, directed in [("karate", False), ("polblogs", True)]:
        g, _ = G.load(name, directed=directed, largest=False)
        pi, _ = P.pagerank(g, tol=1e-14)
        assert np.isclose(pi.sum(), 1)
        assert np.abs(pi - _nx_pagerank(g)).sum() < 1e-9
        assert np.abs(pi - P.pagerank_exact(g)).sum() < 1e-9


def test_error_within_contraction_bound():
    g, _ = G.load("polblogs", directed=True, largest=False)
    exact = P.pagerank_exact(g)
    _, h = P.pagerank(g, exact=exact, tol=1e-13)
    k = np.arange(1, len(h["error"]) + 1)
    assert np.all(np.array(h["error"]) <= 2 * 0.85 ** k + 1e-12)


def test_rate_is_second_eigenvalue():
    for name, directed in [("karate", False), ("email", True), ("polblogs", True)]:
        g, _ = G.load(name, directed=directed, largest=False)
        exact = P.pagerank(g, tol=1e-15, max_iter=5000)[0]
        _, h = P.pagerank(g, exact=exact, tol=1e-14)
        lam = P.second_eigenvalue(g)
        assert abs(P.measured_rate(h["error"]) - lam) < 0.01
        assert abs(abs(P.second_eigenvalue_arnoldi(g)) - lam) < 1e-6


def test_closed_classes_predict_alpha():
    g, info = G.load("polblogs", directed=True, largest=False)
    classes = P.closed_classes(g)
    assert [(c["size"], c["period"]) for c in classes] == [(2, 2)]
    assert P.predicts_alpha(classes) and abs(P.second_eigenvalue(g) - 0.85) < 1e-9
    # Two separate 3-cycles: two closed classes, so λ₂ = α. A single one plus a tail into it: λ₂ = α·(a cube root
    # of unity) because of the period 3.
    two = G.Graph(6, [0, 1, 2, 3, 4, 5], [1, 2, 0, 4, 5, 3], directed=True)
    assert P.predicts_alpha(P.closed_classes(two)) and np.isclose(P.second_eigenvalue(two, 0.7), 0.7)
    tri = G.Graph(4, [0, 1, 2, 3], [1, 2, 0, 0], directed=True)
    cl = P.closed_classes(tri)
    assert [(c["size"], c["period"]) for c in cl] == [(3, 3)] and np.isclose(P.second_eigenvalue(tri, 0.7), 0.7)
    email, _ = G.load("email", directed=True, largest=False)
    assert not P.predicts_alpha(P.closed_classes(email)) and P.second_eigenvalue(email) < 0.8


def test_leaking_dangling_pages():
    g, _ = G.load("polblogs", directed=True, largest=False)
    good, _ = P.pagerank(g)
    bad, h = P.pagerank(g, dangling="leak")
    # Leaking loses almost half the mass, but renormalizing at the end recovers exactly the vector where dangling
    # pages jump according to v: the leaky fixed point is a multiple of it.
    assert h["mass"][-1] < 0.6 and np.abs(good - bad).sum() < 1e-9
    # When the dangling jump w differs from the teleport v (here: personalized v), the choice changes the answer.
    v = np.zeros(g.n)
    v[:50] = 1
    a, _ = P.pagerank(g, v=v)
    b, _ = P.pagerank(g, v=v, w=np.ones(g.n))
    c, _ = P.pagerank(g, v=v, dangling="leak")
    assert np.abs(a - b).sum() > 0.05 and np.abs(a - c).sum() < 1e-9
