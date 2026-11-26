import networkx as nx
import numpy as np

from spectral import graph as G


def _nx(g):
    h = nx.DiGraph() if g.directed else nx.Graph()
    h.add_nodes_from(range(g.n))
    h.add_edges_from(g.edges().tolist())
    return h


def test_products_match_dense():
    rng = np.random.default_rng(0)
    g = G.Graph(30, rng.integers(0, 30, 120), rng.integers(0, 30, 120), rng.random(120), directed=True)
    a = g.dense()
    x = rng.standard_normal(30)
    xb = rng.standard_normal((30, 3))
    assert np.allclose(g.matvec(x), a @ x) and np.allclose(g.rmatvec(x), a.T @ x)
    assert np.allclose(g.matvec(xb), a @ xb) and np.allclose(g.rmatvec(xb), a.T @ xb)


def test_repeated_edges_merge_and_loops_drop():
    g = G.Graph(3, [0, 0, 1, 2], [1, 1, 1, 0])
    assert g.m == 2 and g.dense()[0, 1] == 2 and g.dense()[1, 1] == 0


def test_laplacian_quadratic_form():
    rng = np.random.default_rng(1)
    g = G.erdos_renyi(25, 0.2, rng)
    x = rng.standard_normal(25)
    e = g.edges()
    assert np.isclose(x @ g.laplacian(x), ((x[e[:, 0]] - x[e[:, 1]]) ** 2).sum())
    ev = np.linalg.eigvalsh(g.laplacian_dense(normalized=True))
    assert ev.min() > -1e-12 and ev.max() < 2 + 1e-12


def test_components_and_strong_components_match_networkx():
    rng = np.random.default_rng(2)
    g = G.Graph(200, rng.integers(0, 200, 230), rng.integers(0, 200, 230), directed=True)
    h = _nx(g)
    assert g.components().max() + 1 == nx.number_weakly_connected_components(h)
    scc = g.strongly_connected()
    assert scc.max() + 1 == nx.number_strongly_connected_components(h)
    for c in nx.strongly_connected_components(h):
        assert len(set(scc[list(c)])) == 1


def test_datasets_load():
    sizes = {"karate": (34, 78), "email": (986, 16064), "polblogs": (1222, 16714), "wiki": (4589, 106534)}
    for name, (n, m) in sizes.items():
        g, info = G.load(name)
        assert (g.n, g.m) == (n, m) and len(info["labels"]) == n
        assert g.components().max() == 0


def test_generators():
    rng = np.random.default_rng(3)
    assert G.random_regular(20, 3, rng).degree.tolist() == [3] * 20
    assert G.hypercube(4).degree.tolist() == [4] * 16
    assert G.barbell(5, 2).n == 12 and G.barbell(5, 2).m == 2 * 10 + 3
    assert G.grid(3, 4).m == 3 * 3 + 2 * 4
    g, labels = G.stochastic_block([10, 15], 0.9, 0.0, rng)
    assert g.components().max() >= 1 and len(labels) == 25
