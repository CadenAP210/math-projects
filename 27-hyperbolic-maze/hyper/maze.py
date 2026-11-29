"""Mazes as spanning trees of a room graph.

A room graph is an (n, d) table of neighbours with -1 for "no room there". A maze is a set of open doors,
stored as an (n, d) boolean table, symmetric through nbr_edge. A perfect maze opens exactly the doors of a
spanning tree, so there is one route between any two rooms; extra doors make loops.
"""

from __future__ import annotations

from collections import deque

import numpy as np


class Graph:
    def __init__(self, nbr, nbr_edge):
        self.nbr = np.asarray(nbr)
        self.nbr_edge = np.asarray(nbr_edge)
        self.n, self.d = self.nbr.shape
        self.adj = [[(int(u), k) for k, u in enumerate(row) if u >= 0] for row in self.nbr]

    def empty(self):
        return np.zeros((self.n, self.d), dtype=bool)

    def open_door(self, doors, t, k):
        u = self.nbr[t, k]
        doors[t, k] = True
        doors[u, self.nbr_edge[t, k]] = True

    def walls(self, doors):
        """Inner walls that could be opened: (t, k) with t < neighbour."""
        return [(t, k) for t in range(self.n) for k, u in enumerate(self.nbr[t]) if u > t and not doors[t, k]]


def wilson(g: Graph, rng, root=0):
    """Uniform spanning tree by loop-erased random walks (Wilson, 1996).

    Every spanning tree comes out with the same probability, which no depth-first or randomised-Kruskal
    maze does. Each walk wanders until it hits the tree; remembering only the last exit from each room
    erases its loops for free."""
    doors = g.empty()
    in_tree = np.zeros(g.n, dtype=bool)
    in_tree[root] = True
    nxt = np.full(g.n, -1)
    order = rng.permutation(g.n)
    for s in order:
        u = s
        while not in_tree[u]:
            opts = g.adj[u]
            nxt[u] = rng.integers(len(opts))
            u = opts[nxt[u]][0]
        u = s
        while not in_tree[u]:
            in_tree[u] = True
            v, k = g.adj[u][nxt[u]]
            g.open_door(doors, u, k)
            u = v
    return doors


def backtracker(g: Graph, rng, root=0):
    """Depth-first search with random choices: long winding corridors, few branches."""
    doors = g.empty()
    seen = np.zeros(g.n, dtype=bool)
    seen[root] = True
    stack = [root]
    while stack:
        t = stack[-1]
        opts = [(u, k) for u, k in g.adj[t] if not seen[u]]
        if not opts:
            stack.pop()
            continue
        u, k = opts[rng.integers(len(opts))]
        g.open_door(doors, t, k)
        seen[u] = True
        stack.append(u)
    return doors


def kruskal(g: Graph, rng, root=0):
    """Randomised Kruskal: open walls in random order whenever they join two separate pieces. Many short dead ends."""
    doors = g.empty()
    parent = np.arange(g.n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    walls = g.walls(doors)
    for i in rng.permutation(len(walls)):
        t, k = walls[i]
        u = g.nbr[t, k]
        rt, ru = find(t), find(u)
        if rt != ru:
            parent[rt] = ru
            g.open_door(doors, t, k)
    return doors


ALGORITHMS = {"wilson": wilson, "backtracker": backtracker, "kruskal": kruskal}


def add_loops(g: Graph, doors, fraction, rng):
    """Open a share of the remaining inner walls, chosen at random, so the maze gets cycles."""
    walls = g.walls(doors)
    m = int(round(fraction * g.n))
    for i in rng.choice(len(walls), size=min(m, len(walls)), replace=False):
        g.open_door(doors, *walls[i])
    return doors


def distances(g: Graph, doors, src):
    """Doors to walk from src to every room, and the room each was reached from."""
    dist = np.full(g.n, -1)
    prev = np.full(g.n, -1)
    dist[src] = 0
    dq = deque([src])
    while dq:
        t = dq.popleft()
        for k, u in enumerate(g.nbr[t]):
            if u >= 0 and doors[t, k] and dist[u] < 0:
                dist[u] = dist[t] + 1
                prev[u] = t
                dq.append(u)
    return dist, prev


def route(prev, dst):
    path = [int(dst)]
    while prev[path[-1]] >= 0:
        path.append(int(prev[path[-1]]))
    return path[::-1]


def stats(g: Graph, doors, src=0, ring=None):
    """Shape of a maze: dead ends, branch rooms, and how far the walk to the outer rooms really is."""
    deg = doors.sum(axis=1)
    dist, _ = distances(g, doors, src)
    out = {"rooms": g.n, "dead_ends": float((deg == 1).mean()), "junctions": float((deg >= 3).mean()),
           "doors": int(doors.sum() // 2)}
    if ring is not None:
        out["to_ring_mean"] = float(dist[ring].mean())
        out["to_ring_max"] = int(dist[ring].max())
    return out


# ---- a flat comparison ----

def square_disc(rooms):
    """Square-grid rooms inside a disc, about `rooms` of them, as a room graph with 4 doors each."""
    r = np.sqrt(rooms / np.pi)
    R = int(np.ceil(r)) + 1
    cells = [(x, y) for x in range(-R, R + 1) for y in range(-R, R + 1) if x * x + y * y <= r * r]
    idx = {c: i for i, c in enumerate(cells)}
    moves = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    nbr = np.full((len(cells), 4), -1)
    edge = np.full((len(cells), 4), -1)
    for i, (x, y) in enumerate(cells):
        for k, (dx, dy) in enumerate(moves):
            j = idx.get((x + dx, y + dy))
            if j is not None:
                nbr[i, k] = j
                edge[i, k] = (k + 2) % 4
    centre = idx[(0, 0)]
    boundary = np.array([(nbr[i] < 0).any() for i in range(len(cells))])
    return nbr, edge, centre, boundary, np.array(cells)
