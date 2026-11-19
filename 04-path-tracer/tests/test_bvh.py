import numpy as np
import pytest

from tracer.bvh import BVH, numba_available
from tracer.geometry import intersect_triangles

rng = np.random.default_rng(2)


def soup(n):
    """n small random triangles scattered in a cube: a stress test with lots of overlap."""
    centres = rng.uniform(-5, 5, size=(n, 3))
    v0 = centres + rng.normal(scale=0.3, size=(n, 3))
    v1 = centres + rng.normal(scale=0.3, size=(n, 3))
    v2 = centres + rng.normal(scale=0.3, size=(n, 3))
    return v0, v1, v2


def rays(n):
    o = rng.uniform(-8, 8, size=(n, 3))
    d = rng.normal(size=(n, 3))
    # Include axis-aligned rays: their 1/d is infinite, the classic slab-test trap.
    d[: n // 10] = np.eye(3)[rng.integers(0, 3, n // 10)] * rng.choice([-1, 1], size=(n // 10, 1))
    return o, d / np.linalg.norm(d, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def scene():
    v0, v1, v2 = soup(1500)
    return v0, v1, v2, BVH(v0, v1, v2)


def brute(v0, v1, v2, o, d, tmax=None):
    return intersect_triangles(o, d, v0, v1 - v0, v2 - v0, tmax)


def test_every_triangle_is_in_exactly_one_leaf(scene):
    *_, bvh = scene
    leaves = bvh.count > 0
    covered = np.concatenate([bvh.order[f : f + c] for f, c in zip(bvh.first[leaves], bvh.count[leaves])])
    assert sorted(covered) == list(range(1500))


def test_child_boxes_lie_inside_their_parents(scene):
    *_, bvh = scene
    for k in np.flatnonzero(bvh.count == 0):
        for child in (bvh.left[k], bvh.right[k]):
            assert np.all(bvh.lo[child] >= bvh.lo[k] - 1e-12) and np.all(bvh.hi[child] <= bvh.hi[k] + 1e-12)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_bvh_finds_the_same_nearest_hits_as_brute_force(scene, backend):
    if backend == "numba" and not numba_available():
        pytest.skip("numba not installed")
    v0, v1, v2, bvh = scene
    o, d = rays(3000)
    t_ref, i_ref, u_ref, v_ref = brute(v0, v1, v2, o, d)
    t, i, u, v = bvh.intersect(o, d, backend=backend)
    assert np.array_equal(np.isinf(t), np.isinf(t_ref))
    hit = np.isfinite(t_ref)
    assert np.allclose(t[hit], t_ref[hit], rtol=1e-12)
    assert np.mean(i[hit] == i_ref[hit]) > 0.999  # exact ties may pick either triangle
    assert np.allclose(u[hit & (i == i_ref)], u_ref[hit & (i == i_ref)])


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_occlusion_respects_the_distance_limit(scene, backend):
    if backend == "numba" and not numba_available():
        pytest.skip("numba not installed")
    v0, v1, v2, bvh = scene
    o, d = rays(2000)
    tmax = rng.uniform(0.5, 6.0, size=2000)
    t_ref = brute(v0, v1, v2, o, d)[0]
    assert np.array_equal(bvh.occluded(o, d, tmax, backend=backend), t_ref < tmax)


def test_bvh_visits_far_fewer_triangles_than_brute_force(scene):
    *_, bvh = scene
    o, d = rays(500)
    bvh.intersect(o, d, backend="numpy")
    assert bvh.stats["pair_tests"] < 0.1 * 500 * 1500
