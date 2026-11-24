"""Routing with closures, and multi-stop trips, on top of the search algorithms."""

from __future__ import annotations

import numpy as np

from . import search, tsp
from .search import INF


def closed_states(levels, water):
    """States closed at a water level (metres above NAVD88), or None when nothing is wet."""
    if water is None:
        return None
    closed = np.asarray(levels) <= water
    return closed if closed.any() else None


def route(g, a, b, method="ch", ch=None, closed=None, wet=None, record=False):
    """Route between intersections a and b, avoiding closed states.

    Closing roads only removes options, so it can never make a trip shorter. Hence if the dry route avoids
    every closed road it is still optimal, and the hierarchy built for the dry network can answer. Only when
    the dry route runs through water must the search run again, on the graph with those states cut out.
    Returns the result and a note on what was done."""
    if closed is None:
        return search.route(g, a, b, method, record=record, ch=ch), "dry"
    if method == "ch":
        r = search.route(g, a, b, "ch", record=record, ch=ch)
        if r.found and not closed[r.path].any():
            return r, "dry route still open"
        method = "bidirectional"
        note = "dry route flooded; re-solved"
    else:
        note = "closed roads removed"
    if wet is None:
        wet = g.restrict(~closed)
    return search.route(wet, a, b, method, record=record), note


def table(g, nodes, ch=None, closed=None, wet=None):
    """Travel-time matrix between intersections. Bucket CH queries when dry; one Dijkstra per stop when
    some roads are closed (the hierarchy no longer describes the network)."""
    if closed is None and ch is not None:
        D = ch.table([g.sources(a) for a in nodes], [g.targets(b) for b in nodes])
    else:
        h = wet if wet is not None else (g.restrict(~closed) if closed is not None else g)
        D = []
        for a in nodes:
            dist = search.one_to_all(h, h.sources(a))
            D.append([min((dist[t] for t in h.targets(b)), default=INF) for b in nodes])
    D = np.array(D, float)
    for i, a in enumerate(nodes):
        for j, b in enumerate(nodes):
            if a == b:
                D[i, j] = 0.0
    return D


def plan(g, nodes, mode="loop", ch=None, closed=None, exact_limit=15):
    """Order the stops, then route each leg. Returns a dict with the order, legs and both solvers' costs."""
    wet = g.restrict(~closed) if closed is not None else None
    D = table(g, nodes, ch, closed, wet)
    unreachable = [int(i) for i in range(len(nodes)) if not np.isfinite(D[i]).all() or not np.isfinite(D[:, i]).all()]
    if unreachable:
        return {"ok": False, "unreachable": unreachable}
    heur_cost, heur_seq = tsp.heuristic(D, mode, restarts=0)
    if len(nodes) <= exact_limit:
        cost, seq = tsp.held_karp(D, mode)
        method = "Held–Karp"
    else:
        cost, seq = tsp.heuristic(D, mode, restarts=8)
        method = "2-opt + Or-opt, 8 restarts"
    legs = list(zip(seq, seq[1:])) + ([(seq[-1], seq[0])] if mode == "loop" else [])
    paths = []
    for i, j in legs:
        r, _ = route(g, nodes[i], nodes[j], "ch" if closed is None else "bidirectional", ch=ch, closed=closed, wet=wet)
        paths.append(r.path)
    return {
        "ok": True, "order": seq, "cost": cost, "method": method, "legs": paths,
        "heuristic_cost": heur_cost, "heuristic_order": heur_seq, "nearest_cost": tsp.tour_cost(D, tsp.nearest_neighbour(D, mode), mode),
    }


def directions(g, path):
    """Turn-by-turn: consecutive states on the same street merged, with distance and time."""
    steps = []
    for s in path:
        name = g.name[s] or f"unnamed {(g.highway[s] or '').replace('_', ' ')} road".replace("  ", " ")
        if steps and steps[-1]["name"] == name:
            steps[-1]["meters"] += float(g.length[s])
            steps[-1]["seconds"] += float(g.time[s])
        else:
            steps.append({"name": name, "meters": float(g.length[s]), "seconds": float(g.time[s])})
    return steps
