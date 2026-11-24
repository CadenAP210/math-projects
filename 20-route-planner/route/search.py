"""Shortest paths on the edge-based graph: Dijkstra, A*, and bidirectional Dijkstra.

Every search starts from a set of source states with initial costs (the segments leaving the start
intersection, costed at their own driving time) and finishes at any target state (a segment arriving at the
destination). All of them count the states they settle, which is the measure of work used throughout.
"""

from __future__ import annotations

import heapq
import math
import time as clock
from dataclasses import dataclass, field

import numpy as np

from .osm import EARTH_RADIUS

INF = math.inf


@dataclass
class Result:
    cost: float
    path: list  # states, in driving order
    settled: int
    seconds: float = 0.0
    order: list = field(default_factory=list)  # settled states in order (+1 forward / -1 backward), if recorded
    stats: dict = field(default_factory=dict)

    @property
    def found(self):
        return self.cost < INF


def _unwind(pred, s):
    path = []
    while s != -1:
        path.append(s)
        s = pred[s]
    return path[::-1]


def dijkstra(g, sources, targets, record=False):
    """Dijkstra with a binary heap and lazy deletion.

    Invariant: when a state is popped (settled) its label is the true distance, because every path to it
    leaves the settled set through some unsettled state whose label is already at least the popped key, and
    weights are non-negative. So the first target popped ends an optimal path.
    """
    t0 = clock.perf_counter()
    n = g.n
    dist = [INF] * n
    pred = [-1] * n
    done = bytearray(n)
    goal = bytearray(n)
    for t in targets:
        goal[t] = 1
    heap = []
    for s, c in sources:
        if c < dist[s]:
            dist[s] = c
            heapq.heappush(heap, (c, s))
    first_out, arc_head, arc_w = g.first_out, g.arc_head, g.arc_w
    settled, order = 0, []
    while heap:
        d, v = heapq.heappop(heap)
        if done[v]:
            continue
        done[v] = 1
        settled += 1
        if record:
            order.append(v)
        if goal[v]:
            return Result(d, _unwind(pred, v), settled, clock.perf_counter() - t0, order)
        for k in range(first_out[v], first_out[v + 1]):
            w = arc_head[k]
            nd = d + arc_w[k]
            if nd < dist[w]:
                dist[w] = nd
                pred[w] = v
                heapq.heappush(heap, (nd, w))
    return Result(INF, [], settled, clock.perf_counter() - t0, order)


def one_to_all(g, sources):
    """Distances from the sources to every state (no target): used for tables and for checking."""
    n = g.n
    dist = [INF] * n
    done = bytearray(n)
    heap = []
    for s, c in sources:
        if c < dist[s]:
            dist[s] = c
            heapq.heappush(heap, (c, s))
    first_out, arc_head, arc_w = g.first_out, g.arc_head, g.arc_w
    while heap:
        d, v = heapq.heappop(heap)
        if done[v]:
            continue
        done[v] = 1
        for k in range(first_out[v], first_out[v + 1]):
            w = arc_head[k]
            nd = d + arc_w[k]
            if nd < dist[w]:
                dist[w] = nd
                heapq.heappush(heap, (nd, w))
    return dist


def heuristic(g, goal_node, scale=1.0):
    """h(state) = great-circle distance from the state's end to the goal, divided by the fastest speed.

    It never overestimates, since no road is shorter than the great circle and nothing drives faster than
    vmax; and it is consistent, h(e) <= w(e, f) + h(f), by the triangle inequality on the sphere, because
    w(e, f) is at least the length of f over vmax and that length is at least the great-circle distance
    between f's ends. `scale` > 1 inflates it (weighted A*), which breaks both guarantees on purpose.
    """
    lat = np.radians(g.lat[g.head])
    lon = np.radians(g.lon[g.head])
    p2, l2 = math.radians(g.lat[goal_node]), math.radians(g.lon[goal_node])
    a = np.sin((p2 - lat) / 2) ** 2 + np.cos(lat) * math.cos(p2) * np.sin((l2 - lon) / 2) ** 2
    meters = 2 * EARTH_RADIUS * np.arcsin(np.sqrt(np.minimum(a, 1.0)))
    return (meters / g.vmax * scale).tolist()


def astar(g, sources, targets, goal_node, record=False, scale=1.0, h=None):
    t0 = clock.perf_counter()
    if h is None:
        h = heuristic(g, goal_node, scale)
    n = g.n
    dist = [INF] * n
    pred = [-1] * n
    done = bytearray(n)
    goal = bytearray(n)
    for t in targets:
        goal[t] = 1
    heap = []
    for s, c in sources:
        if c < dist[s]:
            dist[s] = c
            heapq.heappush(heap, (c + h[s], s))
    first_out, arc_head, arc_w = g.first_out, g.arc_head, g.arc_w
    settled, order = 0, []
    while heap:
        _, v = heapq.heappop(heap)
        if done[v]:
            continue
        done[v] = 1
        settled += 1
        if record:
            order.append(v)
        d = dist[v]
        if goal[v]:
            return Result(d, _unwind(pred, v), settled, clock.perf_counter() - t0, order)
        for k in range(first_out[v], first_out[v + 1]):
            w = arc_head[k]
            nd = d + arc_w[k]
            if nd < dist[w]:
                dist[w] = nd
                pred[w] = v
                heapq.heappush(heap, (nd + h[w], w))
    return Result(INF, [], settled, clock.perf_counter() - t0, order)


def bidirectional(g, sources, targets, record=False):
    """Dijkstra from both ends at once, alternating by the smaller queue head.

    The backward label of a state x is the cost from the end of x to the destination. mu is the best
    complete path seen (forward label + backward label at a state both have reached). The search may stop
    once the two queue heads sum to at least mu: any shorter path would have to pass through a state
    unsettled in both directions, whose two labels would each be at least the corresponding head.
    """
    t0 = clock.perf_counter()
    n = g.n
    df, db = [INF] * n, [INF] * n
    pf, pb = [-1] * n, [-1] * n
    sf, sb = bytearray(n), bytearray(n)
    hf, hb = [], []
    for s, c in sources:
        if c < df[s]:
            df[s] = c
            heapq.heappush(hf, (c, s))
    for t in targets:
        db[t] = 0.0
        heapq.heappush(hb, (0.0, t))
    mu, meet = INF, -1
    for t in targets:
        if df[t] < mu:
            mu, meet = df[t], t
    settled, order = 0, []
    fo, ah, aw = g.first_out, g.arc_head, g.arc_w
    fi, at, awi = g.first_in, g.arc_tail, g.arc_w_in
    while hf and hb and hf[0][0] + hb[0][0] < mu:
        forward = hf[0][0] <= hb[0][0]
        heap, dist, other, pred, done = (hf, df, db, pf, sf) if forward else (hb, db, df, pb, sb)
        d, v = heapq.heappop(heap)
        if done[v]:
            continue
        done[v] = 1
        settled += 1
        if record:
            order.append(v if forward else -v - 1)
        first, nbr, wt = (fo, ah, aw) if forward else (fi, at, awi)
        for k in range(first[v], first[v + 1]):
            w = nbr[k]
            nd = d + wt[k]
            if nd < dist[w]:
                dist[w] = nd
                pred[w] = v
                heapq.heappush(heap, (nd, w))
            if other[w] < INF and dist[w] + other[w] < mu:
                mu, meet = dist[w] + other[w], w
    if meet < 0:
        return Result(INF, [], settled, clock.perf_counter() - t0, order)
    path = _unwind(pf, meet)
    v = pb[meet]
    while v != -1:
        path.append(v)
        v = pb[v]
    return Result(mu, path, settled, clock.perf_counter() - t0, order)


def route(g, start_node, end_node, method="dijkstra", record=False, ch=None):
    if start_node == end_node:
        return Result(0.0, [], 0)
    sources, targets = g.sources(start_node), g.targets(end_node)
    if method == "dijkstra":
        return dijkstra(g, sources, targets, record)
    if method == "astar":
        return astar(g, sources, targets, end_node, record)
    if method == "bidirectional":
        return bidirectional(g, sources, targets, record)
    if method == "ch":
        return ch.query(sources, targets, record)
    raise ValueError(method)
