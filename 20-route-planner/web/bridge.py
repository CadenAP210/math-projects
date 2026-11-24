"""The page's entry points. Every route, table and closure the page shows is computed here by the route package."""

from __future__ import annotations

import json
import time

import numpy as np

from route import search, trips
from route.ch import ContractionHierarchy
from route.graph import from_dict

NETS: dict = {}
METHODS = ["dijkstra", "astar", "bidirectional", "ch"]


def _read(url):
    try:
        from pyodide.http import open_url  # synchronous fetch, allowed inside a worker

        return open_url(url).read()
    except ImportError:  # running under CPython, for tests: url is a path
        with open(url) as f:
            return f.read()


def load(profile: str, url: str) -> dict:
    if profile not in NETS:
        t = time.perf_counter()
        d = json.loads(_read(url))
        g = from_dict(d["graph"])
        ch = ContractionHierarchy.from_dict(g, d["ch"])
        levels = np.array([np.inf if x is None else x for x in d["closure"]])
        NETS[profile] = {"g": g, "ch": ch, "levels": levels, "wet": {}, "ms": (time.perf_counter() - t) * 1000}
    net = NETS[profile]
    g = net["g"]
    return {"states": g.n, "turns": g.m, "intersections": len(g.lat), "shortcuts": net["ch"].shortcuts,
            "restricted_turns": g.restricted_turns, "ms": net["ms"]}


def _net(profile, water):
    net = NETS[profile]
    closed = trips.closed_states(net["levels"], water)
    wet = None
    if closed is not None:
        key = round(float(water), 3)
        if key not in net["wet"]:
            net["wet"] = {key: net["g"].restrict(~closed)}  # keep one: water levels change one at a time
        wet = net["wet"][key]
    return net["g"], net["ch"], closed, wet


def _snap(g, p):
    v = g.snap(p[0], p[1])
    return v, [float(g.lat[v]), float(g.lon[v])]


def _summary(g, r):
    return {"found": r.found, "minutes": r.cost / 60 if r.found else None,
            "meters": float(sum(g.length[s] for s in r.path)), "settled": r.settled, "ms": r.seconds * 1000,
            "path": [int(s) for s in r.path]}


def compare(profile: str, a: list, b: list, water: float | None = None) -> dict:
    """All four algorithms on one trip, with the order each settled states in (for the animation)."""
    g, ch, closed, wet = _net(profile, water)
    va, pa = _snap(g, a)
    vb, pb = _snap(g, b)
    out = {"snapped": [pa, pb], "results": {}}
    for m in METHODS:
        r, note = trips.route(g, va, vb, m, ch=ch, closed=closed, wet=wet, record=True)
        s = _summary(g, r)
        s["order"] = [int(x) for x in r.order]
        s["note"] = note
        out["results"][m] = s
    best = out["results"]["dijkstra"]
    out["directions"] = trips.directions(g, best["path"]) if best["found"] else []
    out["closed"] = int(closed.sum()) if closed is not None else 0
    return out


def trip(profile: str, stops: list, mode: str = "loop", water: float | None = None) -> dict:
    g, ch, closed, wet = _net(profile, water)
    t = time.perf_counter()
    snapped = [_snap(g, p) for p in stops]
    nodes = [v for v, _ in snapped]
    res = trips.plan(g, nodes, mode, ch=ch, closed=closed)
    res["snapped"] = [p for _, p in snapped]
    res["ms"] = (time.perf_counter() - t) * 1000
    if res["ok"]:
        res["legs"] = [[int(s) for s in leg] for leg in res["legs"]]
        res["order"] = [int(i) for i in res["order"]]
        res["heuristic_order"] = [int(i) for i in res["heuristic_order"]]
        res["minutes"] = res["cost"] / 60
        res["meters"] = float(sum(g.length[s] for leg in res["legs"] for s in leg))
    return res


def flood(profile: str, water: float | None) -> dict:
    g, _, closed, _ = _net(profile, water)
    if closed is None:
        return {"closed": [], "share": 0.0}
    base = g.orig == np.arange(g.n)
    share = float(np.sum(g.length[closed & base]) / np.sum(g.length[base]))
    return {"closed": [int(s) for s in np.flatnonzero(closed & base)], "share": share}


def warm() -> dict:
    return {"ok": True}


ENDPOINTS = {"load": load, "compare": compare, "trip": trip, "flood": flood, "warm": warm}


def dispatch(fn: str, args_json: str) -> str:
    return json.dumps(ENDPOINTS[fn](**json.loads(args_json)), default=float)
