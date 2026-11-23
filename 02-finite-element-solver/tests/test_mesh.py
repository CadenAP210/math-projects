import numpy as np
import pytest
from scipy.spatial import Delaunay

from fem import geometry as G
from fem import mesh as M
from fem.delaunay import circumcircles, delaunay, orient


def conforming(mesh):
    """Every edge belongs to one or two elements, and the one-element edges are exactly the boundary."""
    E, ee = M.edges(mesh.elems)
    count = np.bincount(ee.ravel(), minlength=len(E))
    bnd = np.sort(mesh.bnd_edges, 1)
    on_bnd = M.edge_lookup(E, bnd)
    return count.max() <= 2 and (count == 1).sum() == len(bnd) and (on_bnd >= 0).all() and (count[on_bnd] == 1).all()


@pytest.mark.parametrize("kind", ["random", "square", "hex"])
def test_delaunay_matches_scipy_and_has_empty_circles(kind):
    rng = np.random.default_rng(1)
    if kind == "random":
        P = rng.random((600, 2))
    elif kind == "square":
        P = np.array([[i, j] for i in range(20) for j in range(20)], float)
    else:
        P = np.array([[i + 0.5 * (j % 2), j * np.sqrt(3) / 2] for i in range(20) for j in range(20)])
    T = delaunay(P)
    assert (orient(P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]) > 0).all()
    C, R2 = circumcircles(P, T)
    d2 = ((P[None, :, :] - C[:, None, :]) ** 2).sum(2)
    assert (d2 >= R2[:, None] * (1 - 1e-9)).all()  # no point strictly inside any circle
    ref = len(Delaunay(P).simplices)
    if kind == "random":
        assert ref - 5 <= len(T) <= ref  # at most a few hull slivers missing
    else:
        assert len(T) == ref


def test_duplicates_are_ignored():
    P = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [1, 0]], float)
    T = delaunay(P)
    assert len(T) == 2 and 4 not in T


@pytest.mark.parametrize("make,h,area", [(G.unit_square, 0.1, 1.0), (G.l_shape, 0.15, 3.0), (G.cantilever, 0.3, 10.0)])
def test_meshes_fill_the_domain(make, h, area):
    m = G.mesh_domain(make(), h)
    assert (m.areas() > 0).all()
    assert m.areas().sum() == pytest.approx(area, rel=1e-12)
    assert m.h() <= 1.8 * h
    assert m.quality().min() > 0.5
    assert conforming(m)


def test_every_polygon_side_gets_its_tag():
    d = G.l_shape()
    m = G.mesh_domain(d, 0.2)
    assert set(m.bnd_tags.tolist()) == set(range(6))
    for a, b, tag in d.sides():
        e = m.bnd_edges[m.bnd_tags == tag]
        L = np.linalg.norm(m.nodes[e[:, 1]] - m.nodes[e[:, 0]], axis=1).sum()
        assert L == pytest.approx(np.linalg.norm(b - a))


def test_bracket_mesh_has_holes_and_tags():
    b = G.bracket(8.0)
    m = G.mesh_domain(b.domain, 3.0)
    assert conforming(m)
    holes = m.boundary_nodes(b.hole_tags)
    r = np.minimum(np.hypot(m.nodes[holes, 0] - 12, m.nodes[holes, 1] - 22),
                   np.hypot(m.nodes[holes, 0] - 12, m.nodes[holes, 1] - 70))
    assert np.allclose(r, 5.0)
    tip = m.boundary_nodes(b.load_tags)
    assert np.allclose(m.nodes[tip, 0], 120.0)


def test_red_refinement_halves_h_and_keeps_shapes():
    m = G.mesh_domain(G.unit_square(), 0.2)
    r = M.refine_uniform(m)
    assert r.n_elems == 4 * m.n_elems
    assert r.h() == pytest.approx(m.h() / 2)
    assert r.quality().min() == pytest.approx(m.quality().min())  # children are similar to the parent
    assert r.areas().sum() == pytest.approx(1.0)
    assert conforming(r)
    assert set(r.bnd_tags.tolist()) == set(m.bnd_tags.tolist())


def test_refinement_snaps_curved_boundaries():
    b = G.bracket(8.0)
    m = M.refine_uniform(M.refine_uniform(G.mesh_domain(b.domain, 4.0)))
    holes = m.boundary_nodes(b.hole_tags)
    r = np.minimum(np.hypot(m.nodes[holes, 0] - 12, m.nodes[holes, 1] - 22),
                   np.hypot(m.nodes[holes, 0] - 12, m.nodes[holes, 1] - 70))
    assert np.allclose(r, 5.0)


def test_bisection_stays_conforming_and_shape_regular():
    m = M.label_longest_edge(G.mesh_domain(G.l_shape(), 0.3))
    q0 = m.quality().min()
    rng = np.random.default_rng(0)
    for _ in range(12):
        marked = rng.choice(m.n_elems, max(1, m.n_elems // 6), replace=False)
        before = m.n_elems
        m = M.bisect(m, marked)
        assert m.n_elems > before
        assert (m.areas() > 0).all()
        assert conforming(m)
    assert m.areas().sum() == pytest.approx(3.0)
    # Newest-vertex bisection only ever produces a bounded number of shapes.
    assert m.quality().min() > 0.5 * q0


def test_bisection_refines_where_asked():
    m = M.label_longest_edge(G.mesh_domain(G.unit_square(), 0.25))
    c = m.nodes[m.elems].mean(1)
    corner = np.flatnonzero(np.hypot(c[:, 0], c[:, 1]) < 0.3)
    for _ in range(6):
        m = M.bisect(m, np.flatnonzero(np.hypot(*m.nodes[m.elems].mean(1).T) < 0.3))
    small = m.diameters()
    c = m.nodes[m.elems].mean(1)
    near = np.hypot(c[:, 0], c[:, 1]) < 0.2
    far = np.hypot(c[:, 0] - 1, c[:, 1] - 1) < 0.3
    assert small[near].max() < 0.5 * small[far].min()
    assert len(corner) > 0
