import numpy as np
import pytest

from tracer.geometry import intersect_plane, intersect_spheres, intersect_triangles, triangle_normals

rng = np.random.default_rng(1)


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_sphere_hit_from_outside_is_the_near_root():
    o = np.array([[0.0, 0.0, -5.0]])
    d = np.array([[0.0, 0.0, 1.0]])
    t, idx = intersect_spheres(o, d, np.array([[0.0, 0, 0]]), np.array([1.0]))
    assert t[0] == pytest.approx(4.0) and idx[0] == 0


def test_sphere_hit_from_inside_is_the_far_root():
    t, _ = intersect_spheres(np.zeros((1, 3)), np.array([[1.0, 0, 0]]), np.zeros((1, 3)), np.array([2.0]))
    assert t[0] == pytest.approx(2.0)


def test_sphere_miss_and_behind():
    o = np.array([[0.0, 3.0, -5.0], [0.0, 0.0, 5.0]])
    d = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    t, idx = intersect_spheres(o, d, np.zeros((1, 3)), np.array([1.0]))
    assert np.all(np.isinf(t)) and np.all(idx == -1)


def test_nearest_of_several_spheres():
    centres = np.array([[0.0, 0, 10], [0.0, 0, 4], [0.0, 0, 7]])
    t, idx = intersect_spheres(np.zeros((1, 3)), np.array([[0.0, 0, 1]]), centres, np.array([1.0, 1.0, 1.0]))
    assert idx[0] == 1 and t[0] == pytest.approx(3.0)


def test_plane():
    t = intersect_plane(np.array([[0.0, 5, 0]]), unit([[0.0, -1, 1]]), np.array([0.0, 1, 0]), 0.0)
    assert t[0] == pytest.approx(5 * np.sqrt(2))
    parallel = intersect_plane(np.array([[0.0, 5, 0]]), np.array([[1.0, 0, 0]]), np.array([0.0, 1, 0]), 0.0)
    assert np.isinf(parallel[0])


def test_moller_trumbore_matches_barycentric_coordinates():
    v0 = rng.normal(size=(50, 3))
    v1 = rng.normal(size=(50, 3))
    v2 = rng.normal(size=(50, 3))
    # Aim each ray at a known point inside its triangle, from a random origin.
    w = rng.dirichlet([1, 1, 1], size=50)
    target = w[:, :1] * v0 + w[:, 1:2] * v1 + w[:, 2:] * v2
    o = target + 3 * rng.normal(size=(50, 3))
    d = unit(target - o)
    for k in range(50):
        t, idx, u, v = intersect_triangles(o[k : k + 1], d[k : k + 1], v0[k : k + 1], v1[k : k + 1] - v0[k : k + 1],
                                           v2[k : k + 1] - v0[k : k + 1])
        assert idx[0] == 0
        assert t[0] == pytest.approx(np.linalg.norm(target[k] - o[k]))
        assert (u[0], v[0]) == pytest.approx((w[k, 1], w[k, 2]))


def test_triangle_misses_outside_edges_and_parallel_rays():
    v0, e1, e2 = np.zeros((1, 3)), np.array([[1.0, 0, 0]]), np.array([[0.0, 1, 0]])
    o = np.array([[0.8, 0.8, -1.0], [0.2, 0.2, 1.0], [0.2, 0.2, -1.0]])
    d = np.array([[0.0, 0, 1], [0.0, 0, 1], [1.0, 0, 0]])
    t, idx, _, _ = intersect_triangles(o, d, v0, e1, e2)
    assert np.all(idx == -1)


def test_triangle_normals_follow_the_winding():
    n = triangle_normals(np.array([[1.0, 0, 0]]), np.array([[0.0, 1, 0]]))
    assert np.allclose(n, [[0, 0, 1]])
