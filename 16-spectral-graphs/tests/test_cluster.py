import itertools

import networkx as nx
import numpy as np

from spectral import cluster as C
from spectral import graph as G


def test_hungarian_matches_brute_force():
    rng = np.random.default_rng(0)
    for shape in [(5, 5), (3, 6), (6, 4)]:
        c = rng.random(shape)
        r, k = C.hungarian(c)
        small, big = sorted(shape)
        best = min(sum(c[i, p[i]] if shape[0] <= shape[1] else c[p[i], i] for i in range(small))
                   for p in itertools.permutations(range(big), small))
        assert np.isclose(c[r, k].sum(), best)


def test_scores():
    a = np.array([0, 0, 1, 1, 2, 2])
    assert C.matched_accuracy(a, (a + 1) % 3) == 1 and np.isclose(C.adjusted_rand(a, a[::-1]), 1)
    assert np.isclose(C.nmi(a, [5, 5, 7, 7, 9, 9]), 1)
    # Rand index for a known pair: sklearn's adjusted_rand_score([0,0,1,1],[0,0,1,2]) = 0.5714...
    assert np.isclose(C.adjusted_rand([0, 0, 1, 1], [0, 0, 1, 2]), 4 / 7)


def test_kmeans_separates_blobs():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(c, 0.1, (30, 2)) for c in [(0, 0), (3, 0), (0, 3)]])
    labels, _, _ = C.kmeans(x, 3, rng)
    assert C.matched_accuracy(np.repeat([0, 1, 2], 30), labels) == 1


def test_modularity_matches_networkx():
    g, info = G.load("karate")
    h = nx.karate_club_graph()
    y = info["labels"]
    assert np.isclose(C.modularity(g, y), nx.community.modularity(h, [set(np.flatnonzero(y == k)) for k in (0, 1)], weight=None))


def test_sweep_conductances_are_correct():
    g, _ = G.load("karate")
    _, v = C.fiedler(g)
    members, phi, prof = C.sweep_cut(g, v)
    order = np.argsort(-v, kind="stable")
    for k in (1, 5, 17, 30):
        assert np.isclose(prof[k - 1], C.conductance(g, order[:k]))
    assert np.isclose(phi, C.conductance(g, members))


def test_karate_and_blogs():
    g, info = G.load("karate")
    assert C.matched_accuracy(info["labels"], C.fiedler_split(g, sweep=True)) > 0.97
    b, binfo = G.load("polblogs")
    y = binfo["labels"]
    # Without regularization the Fiedler vector sits on a few weakly attached blogs; with it the split is political.
    assert C.matched_accuracy(y, C.fiedler_split(b)) < 0.6
    assert C.matched_accuracy(y, C.fiedler_split(b, tau=1.0)) > 0.95
    assert C.matched_accuracy(y, C.leading_eigenvector(b)) > 0.93


def test_louvain_close_to_networkx():
    g, _ = G.load("email")
    h = nx.Graph()
    h.add_edges_from(g.edges().tolist())
    ours = C.modularity(g, C.louvain(g))
    theirs = nx.community.modularity(h, nx.community.louvain_communities(h, seed=1))
    assert ours > theirs - 0.01
