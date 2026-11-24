import numpy as np
import pytest

from topo import data
from topo.mapper import mapper, single_linkage


def test_delay_embedding_shape():
    E = data.delay_embed(np.arange(10.0), 3, 2)
    assert E.shape == (6, 3)
    assert E[0].tolist() == [0, 2, 4] and E[-1].tolist() == [5, 7, 9]


def test_maxmin_spreads_out():
    X = data.circle(500, 0.0)
    idx = data.maxmin(X, 12)
    assert len(set(idx.tolist())) == 12
    P = X[idx]
    D = np.linalg.norm(P[:, None] - P[None], axis=2) + np.eye(12) * 9
    assert D.min() > 0.3  # 12 points on a unit circle: ideal spacing 0.52


def test_lorenz_stays_on_attractor():
    L = data.lorenz(2000)
    assert np.abs(L).max() < 60 and L[:, 2].min() > 0
    # both lobes are visited
    assert (L[:, 0] > 5).any() and (L[:, 0] < -5).any()


def test_single_linkage():
    D = np.array([[0, 1, 5], [1, 0, 5], [5, 5, 0]], float)
    lab = single_linkage(D, 2)
    assert lab[0] == lab[1] != lab[2]


@pytest.mark.parametrize("seed", range(5))
def test_mapper_sees_loops(seed):
    rng = np.random.default_rng(seed)
    X = data.circle(300, 0.03, rng)
    assert mapper(X, X[:, 0], 8).cycles() == 1
    Y = data.figure_eight(400, 0.02, rng)
    assert mapper(Y, Y[:, 1], 10).cycles() == 2
    assert mapper(Y, Y[:, 0], 10).cycles() == 2


def test_mapper_nodes_cover_points():
    X = data.figure_eight(200, 0.02)
    G = mapper(X, X[:, 0], 6)
    assert set(np.concatenate(G.nodes).tolist()) == set(range(200))


def test_mnist_loops():
    imgs, labels = data.mnist()
    for digit, loops in [(0, 1), (1, 0), (8, 2)]:
        idx = np.nonzero(labels == digit)[0][:5]
        assert [data.count_loops(data.ink(imgs[i])) for i in idx].count(loops) >= 4
