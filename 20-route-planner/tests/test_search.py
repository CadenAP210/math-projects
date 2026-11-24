import math
import random

import numpy as np
import pytest

from helpers import key_west, key_west_ch, random_pairs
from route import search
from route.ch import ContractionHierarchy
from route.graph import Graph, _set_arcs


def random_graph(n, m, seed):
    """A random directed graph dressed as a Graph, with positions so A* has something to work with."""
    rng = random.Random(seed)
    lat = np.array([24.5 + rng.random() * 0.05 for _ in range(n)])
    lon = np.array([-81.8 + rng.random() * 0.05 for _ in range(n)])
    g = Graph(lat=lat, lon=lon, osm_id=np.arange(n), tail=np.arange(n), head=np.arange(n),
              time=np.zeros(n), length=np.zeros(n), name=[""] * n, highway=[""] * n, bridge=np.zeros(n, bool),
              geometry=[np.array([[lat[k], lon[k]]]) for k in range(n)], twin=-np.ones(n, int),
              first_out=[], arc_head=[], arc_w=[], first_in=[], arc_tail=[], arc_w_in=[])
    arcs = {}
    for _ in range(m):
        a, b = rng.randrange(n), rng.randrange(n)
        if a != b:
            arcs[a, b] = rng.uniform(0.5, 10) if rng.random() > 0.1 else 0.0
    _set_arcs(g, [(a, b, w) for (a, b), w in arcs.items()])
    g.vmax = 1e9  # positions are decorative here: a huge vmax makes h ~ 0, which is still admissible
    return g.index()


def bellman_ford(g, s):
    dist = [math.inf] * g.n
    dist[s] = 0.0
    for _ in range(g.n):
        changed = False
        for e in range(g.n):
            for f, w in g.out_arcs(e):
                if dist[e] + w < dist[f]:
                    dist[f] = dist[e] + w
                    changed = True
        if not changed:
            break
    return dist


@pytest.mark.parametrize("seed", range(6))
def test_every_algorithm_matches_bellman_ford_on_random_graphs(seed):
    g = random_graph(40, 150, seed)
    ch = ContractionHierarchy(g, witness_settled=5, hop_limit=2)  # starved witnesses: extra shortcuts, same answers
    for s in range(0, 40, 7):
        exact = bellman_ford(g, s)
        for t in range(40):
            if t == s:
                continue
            for method in ("dijkstra", "bidirectional", "ch", "astar"):
                if method == "astar":
                    r = search.astar(g, [(s, 0.0)], [t], t)
                elif method == "ch":
                    r = ch.query([(s, 0.0)], [t])
                else:
                    r = getattr(search, method)(g, [(s, 0.0)], [t])
                assert r.cost == pytest.approx(exact[t]), (method, s, t)
                if r.found:
                    assert r.path[0] == s and r.path[-1] == t
                    assert g.path_cost(r.path) == pytest.approx(exact[t])


def test_all_algorithms_agree_on_key_west():
    g, ch = key_west(), key_west_ch()
    for a, b in random_pairs(g, 150, seed=3):
        costs = {m: search.route(g, a, b, m, ch=ch) for m in ("dijkstra", "astar", "bidirectional", "ch")}
        best = costs["dijkstra"].cost
        for m, r in costs.items():
            assert r.cost == pytest.approx(best, abs=1e-6), m
            if a != b:
                assert g.path_cost(r.path) == pytest.approx(best, abs=1e-6), m
                assert g.tail[r.path[0]] == a and g.head[r.path[-1]] == b


def test_heuristic_is_consistent_on_every_arc():
    g = key_west()
    for goal in (int(g._usable[0]), int(g._usable[len(g._usable) // 2])):
        h = search.heuristic(g, goal)
        worst = max(h[e] - (w + h[f]) for e in range(g.n) for f, w in g.out_arcs(e))
        assert worst <= 1e-9


def test_astar_settles_fewer_states_and_ch_far_fewer():
    g, ch = key_west(), key_west_ch()
    tot = {"dijkstra": 0, "astar": 0, "ch": 0}
    for a, b in random_pairs(g, 100, seed=4):
        for m in tot:
            tot[m] += search.route(g, a, b, m, ch=ch).settled
    assert tot["astar"] < 0.8 * tot["dijkstra"]
    assert tot["ch"] < 0.1 * tot["dijkstra"]


def test_inflated_heuristic_can_lose_optimality_but_never_beats_it():
    g = key_west()
    worse = 0
    for a, b in random_pairs(g, 150, seed=5):
        exact = search.route(g, a, b).cost
        r = search.astar(g, g.sources(a), g.targets(b), b, scale=3.0)
        assert r.cost >= exact - 1e-9
        worse += r.cost > exact + 1e-6
    assert worse > 0


def test_contraction_hierarchy_properties():
    g, ch = key_west(), key_west_ch()
    assert sorted(ch.rank) == list(range(g.n))
    assert all(ch.rank[w] > ch.rank[v] for v in range(g.n) for w, _ in ch.up[v])
    assert all(ch.rank[u] > ch.rank[v] for v in range(g.n) for u, _ in ch.down_in[v])
    # A shortcut is never shorter than the real distance it stands for.
    rng = random.Random(0)
    for (u, w), m in rng.sample(sorted(ch.middle.items()), 30):
        weight = next(c for x, c in ch.up[u] if x == w) if ch.rank[w] > ch.rank[u] else next(c for x, c in ch.down_in[w] if x == u)
        exact = search.dijkstra(g, [(u, 0.0)], [w]).cost
        assert weight >= exact - 1e-6


def test_many_to_many_table_matches_dijkstra():
    g, ch = key_west(), key_west_ch()
    nodes = [int(x) for x in g._usable[:: len(g._usable) // 7][:7]]
    D = ch.table([g.sources(a) for a in nodes], [g.targets(b) for b in nodes])
    for i, a in enumerate(nodes):
        for j, b in enumerate(nodes):
            if a != b:
                assert D[i][j] == pytest.approx(search.route(g, a, b).cost, abs=1e-6)


def test_restricted_graph_respects_closures_and_dry_route_shortcut():
    g = key_west()
    a, b = random_pairs(g, 1, seed=9)[0]
    dry = search.route(g, a, b)
    keep = np.ones(g.n, bool)
    keep[dry.path[len(dry.path) // 2]] = False
    wet = g.restrict(keep)
    r = search.route(wet, a, b)
    assert r.cost >= dry.cost and keep[r.path].all()
    # Closing roads can only lengthen trips, so a dry route that avoids every closure is still optimal.
    other = np.ones(g.n, bool)
    other[[s for s in range(g.n) if s not in set(dry.path)][:500]] = False
    assert search.route(g.restrict(other), a, b).cost == pytest.approx(dry.cost)


def test_snap_finds_usable_intersection():
    g = key_west()
    v = g.snap(24.5594, -81.8065)  # Mallory Square
    assert g.sources(v) and g.targets(v)
