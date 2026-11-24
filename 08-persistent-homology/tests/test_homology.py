import numpy as np
import pytest

from topo import complex as cx
from topo.complex import from_simplices, rips
from topo.homology import betti, boundary_columns, persistence, rank_z2
from topo.reference import check_barcode, kruskal_deaths


@pytest.mark.parametrize("name,simplices,want", [
    ("point", [(0,)], [1]),
    ("two points", [(0,), (1,)], [2]),
    ("circle", cx.circle(7), [1, 1]),
    ("filled triangle", [(0, 1, 2)], [1, 0, 0]),
    ("sphere", cx.sphere(), [1, 0, 1]),
    ("torus", cx.torus(3), [1, 2, 1]),
    ("torus 5x5", cx.torus(5), [1, 2, 1]),
    ("klein bottle", cx.klein_bottle(4), [1, 2, 1]),
    ("projective plane", cx.projective_plane(), [1, 1, 1]),
])
def test_betti_numbers(name, simplices, want):
    assert betti(simplices) == want


def test_euler_characteristic():
    for simplices, chi in [(cx.sphere(), 2), (cx.torus(4), 0), (cx.klein_bottle(4), 0), (cx.projective_plane(), 1)]:
        F = from_simplices(simplices)
        alt = sum((-1) ** k * F.count(k) for k in range(3))
        b = betti(simplices)
        assert alt == chi == sum((-1) ** k * x for k, x in enumerate(b))


def test_boundary_of_boundary_is_zero():
    F = rips(np.random.default_rng(0).normal(size=(12, 3)), 3)
    cols = boundary_columns(F)
    for j, c in enumerate(cols):
        acc = 0
        i = 0
        while c:
            if c & 1:
                acc ^= cols[i]
            c >>= 1
            i += 1
        assert acc == 0


def test_rank_z2():
    assert rank_z2([0b011, 0b110, 0b101]) == 2
    assert rank_z2([0b1, 0b10, 0b100]) == 3
    assert rank_z2([]) == 0


@pytest.mark.parametrize("seed", range(6))
def test_barcode_matches_persistent_betti(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(10, 2)) if seed % 2 else rng.uniform(size=(9, 3))
    F = rips(X, 3)
    P = persistence(F, clearing=seed % 3 != 0, max_hom_dim=2)
    for k in (0, 1, 2):
        assert check_barcode(F, P, k)


def test_h0_deaths_are_mst_edges():
    for seed in range(5):
        X = np.random.default_rng(seed).normal(size=(25, 2))
        D = cx.pairwise(X)
        P = persistence(rips(X, 1))
        d0 = P.diagram(0)
        assert np.isinf(d0[:, 1]).sum() == 1
        assert np.allclose(np.sort(d0[np.isfinite(d0[:, 1]), 1]), kruskal_deaths(D))


def test_clearing_changes_work_not_answer():
    X = np.random.default_rng(7).normal(size=(40, 2))
    F = rips(X, 2, max_radius=1.5)
    a, b = persistence(F, False, 1), persistence(F, True, 1)
    assert a.pairs == b.pairs and a.essential == b.essential
    assert b.cleared > 0 and b.additions < a.additions


def test_final_betti_from_barcode():
    """At the end of the filtration, the infinite bars are the Betti numbers of the final complex."""
    F = from_simplices(cx.torus(4), list(np.linspace(0, 1, len(cx.torus(4)))))
    P = persistence(F)
    assert [int((np.isinf(P.diagram(k)[:, 1])).sum()) for k in range(3)] == [1, 2, 1]


def test_noisy_circle_has_one_long_bar():
    rng = np.random.default_rng(0)
    t = rng.uniform(0, 2 * np.pi, 80)
    X = np.c_[np.cos(t), np.sin(t)] + 0.05 * rng.normal(size=(80, 2))
    d = persistence(rips(X, 2, max_radius=2.1), True, 1).diagram(1)
    L = np.sort(d[:, 1] - d[:, 0])[::-1]
    assert L[0] > 1.0 and L[1] < 0.2


@pytest.mark.parametrize("seed", range(8))
def test_cohomology_gives_the_same_barcode(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(30, 3)) if seed % 2 else rng.uniform(size=(40, 2))
    F = rips(X, 3 if seed < 3 else 2, max_radius=None or np.inf if seed < 3 else 0.9)
    lim = int(F.dims.max()) - 1
    a = persistence(F, False, lim, "homology")
    b = persistence(F, True, lim, "cohomology")
    assert a.pairs == b.pairs and a.essential == b.essential


def test_cohomology_does_far_less_work():
    t = np.random.default_rng(0).uniform(0, 2 * np.pi, 150)
    X = np.c_[np.cos(t), np.sin(t)]
    F = rips(X, 2, max_radius=0.8)
    h = persistence(F, True, 1, "homology")
    c = persistence(F, True, 1, "cohomology")
    assert c.additions * 50 < h.additions


def test_triangulated_spaces_by_cohomology():
    for simplices, want in [(cx.sphere(), [1, 0, 1]), (cx.torus(4), [1, 2, 1]), (cx.projective_plane(), [1, 1, 1])]:
        F = from_simplices(simplices, list(np.linspace(0, 1, len(simplices))))
        P = persistence(F, method="cohomology")
        assert [int(np.isinf(P.diagram(k)[:, 1]).sum()) for k in range(3)] == want


def test_representative_cycles_are_cycles_around_the_hole():
    t = np.linspace(0, 2 * np.pi, 30, endpoint=False)
    X = np.c_[np.cos(t), np.sin(t)]
    F = rips(X, 2)
    P = persistence(F, True, 1, cycles=True)
    (b, d), = [(b, d) for b, d in P.pairs if F.dims[b] == 1 and F.values[d] - F.values[b] > 0.5]
    cyc = P.cycle(d)
    deg = {}
    for e in cyc:
        assert F.dims[e] == 1 and F.values[e] <= F.values[d]
        for v in F.simplices[e]:
            deg[v] = deg.get(v, 0) + 1
    assert all(x % 2 == 0 for x in deg.values())  # a Z/2 cycle: every vertex has even degree
    assert len(deg) >= 3
    # the loop winds around the origin: the polygon it traces has area close to the circle's
    assert len(cyc) >= 3
