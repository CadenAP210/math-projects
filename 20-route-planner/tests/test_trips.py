"""Routing around closures, multi-stop plans, and the page's bridge."""

import json
import os
import random

import numpy as np
from helpers import HERE, key_west, key_west_ch, random_pairs

from route import search, trips, tsp


def test_closed_route_matches_search_on_restricted_graph():
    """Whatever shortcut trips.route takes (reuse the dry route, or re-solve), the answer must equal a plain
    Dijkstra on the graph with the closed states removed."""
    g, ch = key_west(), key_west_ch()
    rng = np.random.default_rng(3)
    for share in (0.02, 0.1):
        closed = np.zeros(g.n, bool)
        base = np.flatnonzero(g.orig == np.arange(g.n))
        closed[rng.choice(base, int(share * len(base)), replace=False)] = True
        closed |= closed[g.orig]  # copies share their original's fate
        wet = g.restrict(~closed)
        notes = set()
        for a, b in random_pairs(g, 60, seed=4):
            expect = search.route(wet, a, b, "dijkstra")
            for method in ("ch", "astar", "bidirectional"):
                r, note = trips.route(g, a, b, method, ch=ch, closed=closed, wet=wet)
                notes.add(note)
                assert r.found == expect.found
                if r.found:
                    assert abs(r.cost - expect.cost) < 1e-6
                    assert not closed[r.path].any()
        assert {"dry route still open", "dry route flooded; re-solved"} <= notes


def test_table_dry_and_wet_agree_with_search():
    g, ch = key_west(), key_west_ch()
    nodes = [a for a, _ in random_pairs(g, 6, seed=9)]
    D = trips.table(g, nodes, ch)
    E = trips.table(g, nodes, None, np.zeros(g.n, bool))
    assert np.allclose(D, E)
    for i, a in enumerate(nodes):
        for j, b in enumerate(nodes):
            assert abs(D[i, j] - search.route(g, a, b).cost) < 1e-6


def test_plan_is_optimal_and_legs_add_up():
    g, ch = key_west(), key_west_ch()
    rng = random.Random(1)
    nodes = rng.sample(list(g._usable), 7)
    for mode in ("loop", "open"):
        res = trips.plan(g, nodes, mode, ch=ch)
        D = trips.table(g, nodes, ch)
        assert abs(res["cost"] - tsp.brute_force(D, mode)[0]) < 1e-6
        assert res["order"][0] == 0
        legs = sum(g.path_cost(p) for p in res["legs"])
        assert abs(legs - res["cost"]) < 1e-3
        assert res["heuristic_cost"] >= res["cost"] - 1e-9


def test_plan_reports_stops_cut_off():
    g, ch = key_west(), key_west_ch()
    a, b = random_pairs(g, 1, seed=5)[0]
    closed = np.zeros(g.n, bool)
    closed[g._leaving[b]] = True
    closed[g._arriving[b]] = True
    closed |= closed[g.orig]
    res = trips.plan(g, [a, b], "loop", ch=ch, closed=closed)
    assert not res["ok"] and res["unreachable"]


def test_directions_merge_streets_and_sum_to_route():
    g = key_west()
    a, b = random_pairs(g, 1, seed=2)[0]
    r = search.route(g, a, b)
    steps = trips.directions(g, r.path)
    assert abs(sum(s["seconds"] for s in steps) - sum(g.time[s] for s in r.path)) < 1e-6
    assert all(x["name"] != y["name"] for x, y in zip(steps, steps[1:]))


def test_bridge_round_trip():
    from web import bridge

    path = os.path.join(HERE, "..", "data", "web", "car.json")
    info = bridge.load("car", path)
    assert info["states"] == key_west().n
    places = json.load(open(os.path.join(HERE, "..", "data", "web", "tides.json")))["places"]
    a, b = places["Key West International Airport"], places["Mallory Square"]
    dry = json.loads(bridge.dispatch("compare", json.dumps({"profile": "car", "a": a, "b": b, "water": 0.0})))
    costs = {m: r["minutes"] for m, r in dry["results"].items()}
    assert max(costs.values()) - min(costs.values()) < 1e-6
    deep = json.loads(bridge.dispatch("compare", json.dumps({"profile": "car", "a": a, "b": b, "water": 0.9})))
    assert deep["closed"] > 0
    for r in deep["results"].values():
        assert r["minutes"] is None or r["minutes"] >= costs["dijkstra"] - 1e-9
