import numpy as np
import pytest
from scipy.spatial import ConvexHull
from scipy.spatial import Delaunay as ScipyDelaunay

from geom.delaunay import Delaunay, GeometryError, empty_circle_violations, hilbert_order
from geom.hull import contains_all, convex_hull, is_convex_polygon

U = 2.0**-53


def tri_set(tris):
    return {tuple(sorted(t)) for t in np.asarray(tris).tolist()}


def empty_circles(dt, pts):
    """Brute force over every (triangle, point) pair: no point strictly inside a circumcircle."""
    return empty_circle_violations(pts, dt.triangles) == 0


def random_input(rng, k):
    """A mix of easy and nasty inputs: uniform, integer grids (many cocircular quadruples), duplicates,
    collinear runs, points on a circle, clusters at very different scales."""
    n = int(rng.integers(3, 30))
    kind = k % 6
    if kind == 0:
        return rng.random((n, 2))
    if kind == 1:
        return rng.integers(0, 5, size=(n, 2)).astype(float)
    if kind == 2:
        p = rng.random((n, 2))
        return np.vstack([p, p[: n // 3]])
    if kind == 3:
        t = rng.random(n)
        return np.vstack([np.c_[t, 2 * t + 1], rng.random((int(rng.integers(0, 3)), 2))])
    if kind == 4:
        th = rng.integers(0, 12, size=n) * np.pi / 6
        return np.round(np.c_[np.cos(th), np.sin(th)], 12)
    return np.vstack([rng.random((n, 2)) * 1e-6, rng.random((n, 2)) * 1e6])


def test_matches_scipy_on_random_points():
    rng = np.random.default_rng(0)
    for n in (10, 100, 1000, 5000):
        p = rng.random((n, 2))
        assert tri_set(Delaunay(p).triangles) == tri_set(ScipyDelaunay(p).simplices)


def test_thousands_of_random_inputs_keep_every_property():
    rng = np.random.default_rng(1)
    for k in range(2000):
        pts = random_input(rng, k)
        dt = Delaunay(pts, seed=k)
        assert dt.check() == []
        V, E, F = dt.euler()
        assert V - E + F == 2, (k, V, E, F)
        assert empty_circles(dt, pts), k
        # The hull walk around the ghost triangles must contain every point and be convex at its corners.
        h = convex_hull(pts)
        if len(h) >= 3:
            assert set(h) <= set(dt.hull()) | set(dt.duplicate_of)
            assert is_convex_polygon(pts, h) and contains_all(pts, h)


def test_triangle_count_follows_from_euler():
    rng = np.random.default_rng(2)
    p = rng.random((500, 2))
    dt = Delaunay(p)
    h = len(dt.hull())
    assert len(dt.triangles) == 2 * len(p) - 2 - h


def test_insertion_order_does_not_matter_in_general_position():
    rng = np.random.default_rng(3)
    p = rng.random((300, 2))
    ref = tri_set(Delaunay(p, order="given").triangles)
    for seed in range(3):
        assert tri_set(Delaunay(p, seed=seed).triangles) == ref
    inc = Delaunay()
    for x, y in p:
        inc.insert(x, y)
    assert tri_set(inc.triangles) == ref


def test_duplicates_collinear_and_tiny_inputs():
    assert len(Delaunay(np.zeros((5, 2))).triangles) == 0
    line = np.c_[np.arange(10.0), 3 * np.arange(10.0)]
    dt = Delaunay(line)
    assert len(dt.triangles) == 0 and len(dt.edges()) == 9 and sum(dt.euler()[::2]) - dt.euler()[1] == 2
    dt = Delaunay(np.vstack([line, [[5.0, 0.0]]]))
    assert len(dt.triangles) == 9 and dt.check() == []
    grid = np.array([[i, j] for i in range(15) for j in range(15)], float)
    dt = Delaunay(np.vstack([grid, grid]))
    assert len(dt.duplicate_of) == 225 and len(dt.triangles) == 2 * 14 * 14 and dt.locally_delaunay()


def test_brute_force_checker_catches_a_bad_triangulation():
    p = np.array([[0, 0], [2, 0], [2, 1], [0, 1.0]])
    assert empty_circle_violations(p, [[0, 1, 2], [0, 2, 3]]) == 0  # cocircular: both diagonals are fine
    q = np.array([[0, 0], [4, 0], [4, 1], [0, 1], [2, 0.5]])
    assert empty_circle_violations(q, [[0, 1, 2], [0, 2, 3]]) > 0
    assert empty_circle_violations(q, Delaunay(q).triangles) == 0


def test_cocircular_points():
    th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    p = np.c_[np.cos(th), np.sin(th)]
    dt = Delaunay(p)
    assert len(dt.triangles) == 62 and dt.check() == [] and empty_circles(dt, p)


def test_floating_point_predicates_break_the_triangulation():
    broken = 0
    for s in range(60):
        rng = np.random.default_rng(s)
        t = 0.5 + rng.integers(0, 64, size=40) * U * 8
        p = np.vstack([np.c_[t, t + rng.integers(-2, 3, size=40) * U], [[0.4, 0.6], [0.6, 0.4], [0.2, 0.1]]])
        try:
            bad = Delaunay(p, exact=False, seed=s).check() != []
        except (GeometryError, KeyError, IndexError):
            bad = True
        broken += bad
        good = Delaunay(p, seed=s)
        assert good.check() == [] and good.locally_delaunay()
    assert broken > 10


def test_float_hull_misses_points_exact_hull_does_not():
    misses = 0
    for s in range(50):
        rng = np.random.default_rng(s)
        t = 0.5 + rng.integers(0, 64, size=30) * U * 8
        p = np.vstack([np.c_[t, t + rng.integers(-3, 4, size=30) * U], [[24.0, 24.0], [12.0, 12.0]]])
        misses += not contains_all(p, convex_hull(p, exact=False))
        h = convex_hull(p)
        assert contains_all(p, h) and is_convex_polygon(p, h)
    assert misses > 25


def test_hull_matches_scipy():
    rng = np.random.default_rng(5)
    for n in (3, 10, 100, 2000):
        p = rng.random((n, 2))
        assert set(convex_hull(p)) == set(ConvexHull(p).vertices)
    c = np.array([[0, 0], [2, 0], [1, 0], [2, 2], [0, 2], [1, 1], [0, 1]], float)
    assert convex_hull(c) == [0, 1, 3, 4]


def test_hilbert_order_keeps_neighbours_close():
    rng = np.random.default_rng(6)
    p = rng.random((4000, 2))
    o = hilbert_order(p[:, 0], p[:, 1])
    step = np.hypot(*np.diff(p[o], axis=0).T).mean()
    assert sorted(o) == list(range(4000)) and step < 0.03


# ---------------------------------------------------------------------------------------------- constrained


def test_square_with_a_hole():
    rng = np.random.default_rng(7)
    outer = [(0, 0), (10, 0), (10, 10), (0, 10)]
    inner = [(3, 3), (7, 3), (7, 7), (3, 7)]
    p = np.array(outer + inner + list(rng.random((80, 2)) * 10))
    dt = Delaunay(p)
    for ring in ([0, 1, 2, 3], [4, 5, 6, 7]):
        for k in range(4):
            dt.insert_segment(ring[k], ring[(k + 1) % 4])
    assert dt.check() == [] and dt.locally_delaunay()
    edges = {tuple(e) for e in dt.edges().tolist()}
    assert dt.constrained <= edges
    c = p[dt.triangles].mean(1)
    in_hole = (c[:, 0] > 3) & (c[:, 0] < 7) & (c[:, 1] > 3) & (c[:, 1] < 7)
    assert (dt.domain() == ~in_hole).all()


def test_many_random_constraints():
    from geom.predicates import orient_exact as o

    for s in range(20):
        rng = np.random.default_rng(100 + s)
        p = rng.random((150, 2))
        dt = Delaunay(p, seed=s)
        segs = []

        def crosses(a, b, c, d):
            A, B, C, D = p[a], p[b], p[c], p[d]
            return o(*A, *B, *C) * o(*A, *B, *D) < 0 and o(*C, *D, *A) * o(*C, *D, *B) < 0

        for i in range(0, 40, 2):
            if not any(crosses(i, i + 1, a, b) for a, b in segs):
                dt.insert_segment(i, i + 1)
                segs.append((i, i + 1))
        assert dt.check() == [] and dt.locally_delaunay()
        assert {(min(a, b), max(a, b)) for a, b in segs} <= {tuple(e) for e in dt.edges().tolist()}
        for q in rng.random((100, 2)):  # later points respect the constraints
            dt.insert(*q)
        assert dt.check() == [] and dt.locally_delaunay()
        assert dt.constrained <= {tuple(e) for e in dt.edges().tolist()}


def test_segment_through_a_vertex_is_split_and_crossings_are_refused():
    p = np.array([[0, 0], [4, 0], [2, 0], [1, 0], [2, 2], [2, -2], [3, 1], [1, -1]], float)
    dt = Delaunay(p)
    dt.insert_segment(0, 1)
    assert dt.constrained == {(0, 3), (2, 3), (1, 2)}
    dt = Delaunay(np.array([[0, 0], [4, 4], [0, 4], [4, 0], [2, 5], [2, -1]], float))
    dt.insert_segment(0, 1)
    with pytest.raises(ValueError):
        dt.insert_segment(2, 3)
    assert dt.check() == []
