from collections import Counter

import numpy as np

from hyper import maze as Z
from hyper.tiling import build


def test_perfect_mazes():
    T = build(7, 3, 5)
    g = Z.Graph(T.nbr, T.nbr_edge)
    for name, f in Z.ALGORITHMS.items():
        d = f(g, np.random.default_rng(3))
        for t in range(T.n):
            for k in range(7):
                if T.nbr[t, k] >= 0:
                    assert d[t, k] == d[T.nbr[t, k], T.nbr_edge[t, k]]
                else:
                    assert not d[t, k]
        assert d.sum() // 2 == T.n - 1
        dist, prev = Z.distances(g, d, 0)
        assert (dist >= 0).all(), name
        r = Z.route(prev, T.n - 1)
        assert r[0] == 0 and r[-1] == T.n - 1 and len(r) == dist[-1] + 1


def test_loops():
    T = build(7, 3, 4)
    g = Z.Graph(T.nbr, T.nbr_edge)
    d = Z.wilson(g, np.random.default_rng(0))
    Z.add_loops(g, d, 0.1, np.random.default_rng(0))
    assert d.sum() // 2 == T.n - 1 + round(0.1 * T.n)


def test_wilson_is_uniform():
    """K4 has 16 spanning trees; Wilson's algorithm should hit each about equally often."""
    nbr = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    edge = np.array([[nbr[u].tolist().index(t) for u in nbr[t]] for t in range(4)])
    g = Z.Graph(nbr, edge)
    rng = np.random.default_rng(5)
    n = 16000
    c = Counter()
    for _ in range(n):
        d = Z.wilson(g, rng, root=int(rng.integers(4)))
        c[tuple(map(tuple, d.astype(int)))] += 1
    assert len(c) == 16
    chi2 = sum((v - n / 16) ** 2 / (n / 16) for v in c.values())
    assert chi2 < 37.7  # 99.9th percentile of chi-square with 15 degrees of freedom
    # the backtracker is not uniform: from a fixed root it only makes the 3! Hamiltonian paths
    c2 = Counter(tuple(map(tuple, Z.backtracker(g, rng).astype(int))) for _ in range(2000))
    assert len(c2) == 6


def test_flat_disc():
    nbr, edge, c, bd, cells = Z.square_disc(500)
    assert abs(len(nbr) - 500) < 40 and tuple(cells[c]) == (0, 0)
    for t in range(len(nbr)):
        for k in range(4):
            if nbr[t, k] >= 0:
                assert nbr[nbr[t, k], edge[t, k]] == t
