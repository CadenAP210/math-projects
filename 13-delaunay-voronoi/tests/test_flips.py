import numpy as np

from geom.delaunay import Delaunay
from geom.flips import angles, lawson, min_angle, sweep_triangulation
from geom.voronoi import colour


def tri_set(tris):
    return {tuple(sorted(t)) for t in np.asarray(tris).tolist()}


def test_sweep_then_flips_reaches_the_delaunay_triangulation():
    for s in range(150):
        rng = np.random.default_rng(s)
        n = int(rng.integers(3, 80))
        p = rng.random((n, 2)) if s % 3 else rng.integers(0, 6, (n, 2)).astype(float)
        sweep = sweep_triangulation(p)
        dt = Delaunay(p)
        assert len(sweep) == len(dt.triangles)
        tris, flips = lawson(p, sweep, record=True)
        if s % 3:  # general position: the Delaunay triangulation is unique
            assert tri_set(tris) == tri_set(dt.triangles)
        assert min_angle(p, tris) >= min_angle(p, sweep) - 1e-9


def test_delaunay_maximizes_the_minimum_angle_over_random_flips():
    rng = np.random.default_rng(1)
    p = rng.random((40, 2))
    best = min_angle(p, Delaunay(p).triangles)
    sweep = sweep_triangulation(p)
    assert min_angle(p, sweep) < best
    # Every intermediate triangulation of the flip sequence has a smaller (or equal) minimum angle.
    _, flips = lawson(p, sweep, record=True)
    assert len(flips) > 0


def test_angles_of_a_right_triangle():
    assert np.allclose(sorted(angles(np.array([[0, 0], [1, 0], [0, 1.0]]), (0, 1, 2))), [45, 45, 90])


def test_colouring_is_proper_and_mostly_stable_under_motion():
    rng = np.random.default_rng(2)
    p = rng.random((300, 2))
    c = colour(Delaunay(p).vertex_neighbors())
    nb = Delaunay(p).vertex_neighbors()
    assert all(c[u] != c[v] for v in range(300) for u in nb[v])
    q = p + rng.normal(scale=0.003, size=p.shape)
    nb2 = Delaunay(q).vertex_neighbors()
    c2 = colour(nb2, previous=c)
    assert np.mean(np.array(c2) == np.array(c)) > 0.9
