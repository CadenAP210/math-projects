import numpy as np
import pytest

from hyper import mobius as mb
from hyper.tiling import build, corner_ids, generators


@pytest.fixture(scope="module")
def T():
    return build(7, 3, 6)


def test_layer_counts_follow_the_recurrence():
    c = build(7, 3, 8).layer_counts()
    assert c.tolist()[:3] == [1, 7, 21]
    for n in range(3, len(c)):
        assert c[n] == 3 * c[n - 1] - c[n - 2]


def test_generator_relations():
    A, B = generators(7, 3)

    def power(m, n):
        r = mb.I
        for _ in range(n):
            r = mb.compose(r, m)
        return r

    for m, n in ((A, 7), (B, 2), (mb.compose(A, B), 3)):
        a, b = power(m, n)
        assert abs(b) < 1e-12 and abs(abs(a) - 1) < 1e-12 and abs(a.imag) < 1e-12  # +- identity


def test_neighbours(T):
    inner = T.layer < T.layers
    assert (T.nbr[inner] >= 0).all()
    for t in range(T.n):
        for k in range(7):
            u = T.nbr[t, k]
            if u < 0:
                continue
            j = T.nbr_edge[t, k]
            assert T.nbr[u, j] == t and T.nbr_edge[u, j] == k
            # the frames really are related by A^k B = (turn by j)
            m = mb.compose(T.M(t), mb.compose(mb.rotation(2 * np.pi * k / 7), generators(7, 3)[1]))
            rel = mb.compose(mb.inverse(T.M(u)), m)
            assert abs(rel[1]) < 1e-8 and abs(np.angle(np.exp(1j * (mb.rotation_angle(rel) - 2 * np.pi * j / 7)))) < 1e-8
    c = T.centres()
    for t in range(0, T.n, 37):
        for u in T.nbr[t][T.nbr[t] >= 0]:
            assert abs(mb.distance(c[t], c[u]) - 2 * T.r_in) < 1e-8


def test_three_tiles_at_every_corner(T):
    ids, pos = corner_ids(T)
    inner = T.layer <= T.layers - 1
    counts = np.bincount(ids.ravel())
    # a corner of an inner tile is fully surrounded
    assert (counts[np.unique(ids[inner])] == 3).all()
    # and the corner positions are where the tiles say
    assert np.allclose(pos[ids], T.corners(), atol=1e-10)


def test_other_tilings():
    assert build(5, 4, 4).layer_counts().tolist() == [1, 5, 15, 40, 105]
    assert build(8, 3, 3).layer_counts().tolist() == [1, 8, 32, 120]
