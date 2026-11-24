import numpy as np
from itertools import combinations

from topo.complex import from_simplices, pairwise, rips


def test_pairwise_matches_loops():
    X = np.random.default_rng(0).normal(size=(15, 3))
    D = pairwise(X)
    for i in range(15):
        for j in range(15):
            assert abs(D[i, j] - np.linalg.norm(X[i] - X[j])) < 1e-12


def test_rips_matches_brute_force():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(11, 2))
    D = pairwise(X)
    F = rips(X, max_dim=3)
    want = {}
    for k in range(1, 5):
        for s in combinations(range(11), k):
            want[s] = max((D[a, b] for a, b in combinations(s, 2)), default=0.0)
    got = dict(zip(F.simplices, F.values))
    assert got.keys() == want.keys()
    assert all(abs(got[s] - want[s]) < 1e-12 for s in want)


def test_radius_cap_drops_long_simplices():
    X = np.random.default_rng(2).normal(size=(20, 2))
    F = rips(X, 2, max_radius=0.8)
    assert F.values.max() <= 0.8
    full = rips(X, 2)
    assert set(F.simplices) == {s for s, v in zip(full.simplices, full.values) if v <= 0.8}


def test_faces_come_before_cofaces():
    X = np.random.default_rng(3).normal(size=(14, 3))
    for F in [rips(X, 3), from_simplices([(0, 1, 2), (2, 3), (1, 3, 4)], [2.0, 1.0, 0.5])]:
        for s in F.simplices:
            for f in combinations(s, len(s) - 1) if len(s) > 1 else []:
                assert F.index[f] < F.index[s]
                assert F.values[F.index[f]] <= F.values[F.index[s]]


def test_from_simplices_closes_under_faces():
    F = from_simplices([(0, 1, 2)])
    assert sorted(F.simplices) == [(0,), (0, 1), (0, 1, 2), (0, 2), (1,), (1, 2), (2,)]
