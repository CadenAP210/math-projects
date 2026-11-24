import numpy as np
import pytest

from helpers import key_west
from route import flood, tsp


@pytest.mark.parametrize("mode", ["loop", "fixed", "open"])
def test_held_karp_matches_brute_force(mode):
    rng = np.random.default_rng(1)
    for n in range(2, 9):
        D = rng.uniform(1, 100, (n, n))
        np.fill_diagonal(D, 0)
        c, seq = tsp.held_karp(D, mode)
        b, _ = tsp.brute_force(D, mode)
        assert c == pytest.approx(b)
        assert tsp.tour_cost(D, seq, mode) == pytest.approx(c)
        assert sorted(seq) == list(range(n)) and seq[0] == 0
        if mode == "fixed":
            assert seq[-1] == n - 1


@pytest.mark.parametrize("mode", ["loop", "fixed", "open"])
def test_local_search_is_valid_and_never_beats_the_optimum(mode):
    rng = np.random.default_rng(2)
    for _ in range(30):
        n = int(rng.integers(4, 11))
        D = rng.uniform(1, 100, (n, n))
        np.fill_diagonal(D, 0)
        opt, _ = tsp.held_karp(D, mode)
        c, seq = tsp.heuristic(D, mode)
        assert sorted(seq) == list(range(n)) and seq[0] == 0
        assert c == pytest.approx(tsp.tour_cost(D, seq, mode)) and c >= opt - 1e-9


def test_two_opt_handles_asymmetric_reversal():
    # Going round 0->1->2->3 is cheap one way and dear the other; 2-opt must count the reversed inside.
    D = np.full((4, 4), 10.0)
    np.fill_diagonal(D, 0)
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        D[a, b] = 1
    start = [0, 3, 2, 1]
    seq = tsp.two_opt(D, start, "loop")
    assert tsp.tour_cost(D, seq) < tsp.tour_cost(D, start)
    assert tsp.heuristic(D, "loop")[0] == pytest.approx(4)
    # Every 2-opt move it takes must really be an improvement when recomputed from scratch.
    rng = np.random.default_rng(4)
    for _ in range(50):
        D = rng.uniform(1, 50, (9, 9))
        for mode in ("loop", "fixed", "open"):
            seq0 = [0, *rng.permutation(range(1, 8)).tolist(), 8]
            assert tsp.tour_cost(D, tsp.two_opt(D, seq0, mode), mode) <= tsp.tour_cost(D, seq0, mode) + 1e-9


def test_euclidean_triangle_inequality_example_from_or_opt():
    pts = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [3, 1], [0, 1]], float)
    D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    c, _ = tsp.heuristic(D, "loop")
    assert c == pytest.approx(tsp.held_karp(D, "loop")[0])


def brute_spill(elev):
    """Fixed-point iteration of spill = max(elev, min neighbour spill), seeded on the border."""
    rows, cols = elev.shape
    s = np.full(elev.shape, np.inf)
    border = np.zeros(elev.shape, bool)
    border[0], border[-1], border[:, 0], border[:, -1] = True, True, True, True
    s[border] = elev[border]
    while True:
        pad = np.pad(s, 1, constant_values=np.inf)
        nb = np.minimum.reduce([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]])
        new = np.where(border, elev, np.maximum(elev, np.minimum(s, nb)))
        if np.array_equal(new, s):
            return s
        s = new


def test_priority_flood_matches_fixed_point():
    rng = np.random.default_rng(3)
    for _ in range(5):
        elev = rng.uniform(-1, 3, (20, 25)).astype(np.float32)
        assert np.allclose(flood.priority_flood(elev), brute_spill(elev.astype(float)))


def test_basin_behind_a_ridge_stays_dry_until_the_ridge_is_topped():
    elev = np.full((7, 7), -2.0, np.float32)
    elev[1:6, 1:6] = 2.0   # a ring of high ground
    elev[2:5, 2:5] = 0.0   # a hollow inside it
    elev[3, 1] = 1.0       # with a low notch in the ring
    s = flood.priority_flood(elev)
    assert s[3, 3] == pytest.approx(1.0)  # the hollow fills when water reaches the notch, not at 0
    assert s[0, 0] == -2.0


def test_key_west_closures_grow_with_the_water_and_spare_bridges():
    g = key_west()
    grid = flood.Grid.from_tiles(flood.os.path.join(flood.os.path.dirname(__file__), "..", "data", "raw", "terrarium"))
    grid.flood_fill()
    levels = flood.closure_levels(g, grid)
    assert np.all(np.isinf(levels[g.bridge]))
    counts = [(levels <= w).sum() for w in (0.0, 0.35, 0.65, 0.97)]
    assert counts == sorted(counts) and counts[0] == 0 and counts[-1] > 0.3 * g.n


def test_datum_conversion_matches_noaa_key_west():
    # NWS minor flooding at Key West is 2.276 m above station datum; MLLW is 1.390 and NAVD88 1.928.
    assert flood.mllw_to_navd88(2.276 - 1.390) == pytest.approx(2.276 - 1.928)
    assert flood.navd88_to_mllw(flood.mllw_to_navd88(0.7)) == pytest.approx(0.7)
