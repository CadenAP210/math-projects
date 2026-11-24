"""Mapper (Singh, Mémoli, Carlsson 2007): a graph summary of high-dimensional data.

Choose a lens f: X → ℝ, cover its range with overlapping intervals, cluster the points in each preimage, and make
one node per cluster. Two nodes share an edge when their clusters share points. Because the intervals overlap, a
loop in the data becomes a cycle in the graph.

Clustering is single linkage cut at a fixed scale ε, which is exactly the H₀ picture: two points are in one cluster
when a chain of steps shorter than ε joins them (the connected components of the Rips complex at scale ε).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .complex import pairwise


def single_linkage(D: np.ndarray, eps: float) -> np.ndarray:
    """Component label of each point in the graph with edges where D ≤ eps."""
    n = len(D)
    labels = -np.ones(n, dtype=int)
    A = D <= eps
    c = 0
    for s in range(n):
        if labels[s] >= 0:
            continue
        stack = [s]
        labels[s] = c
        while stack:
            u = stack.pop()
            for v in np.nonzero(A[u] & (labels < 0))[0]:
                labels[v] = c
                stack.append(int(v))
        c += 1
    return labels


@dataclass
class MapperGraph:
    nodes: list          # arrays of point indices
    edges: list          # (i, j) node pairs
    interval: list       # cover-interval index of each node
    lens_mean: np.ndarray

    def components(self) -> int:
        parent = list(range(len(self.nodes)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i, j in self.edges:
            parent[find(i)] = find(j)
        return len({find(i) for i in range(len(self.nodes))})

    def cycles(self) -> int:
        """First Betti number of the graph: E − V + components."""
        return len(self.edges) - len(self.nodes) + self.components()


def mapper(X, lens, intervals: int = 10, overlap: float = 0.5, eps: float | None = None, min_size: int = 1):
    X = np.asarray(X, dtype=float)
    lens = np.asarray(lens, dtype=float)
    D = pairwise(X)
    if eps is None:
        # default scale: twice the longest minimum-spanning-tree edge. The MST edge alone is the smallest ε joining
        # the whole cloud, but cutting the cloud into slabs removes the detours some chains need; at 2× the circle
        # and figure-eight tests come out right for 20 of 20 seeds (1.5× gives 18 of 20).
        from .reference import kruskal_deaths

        eps = 2.0 * float(kruskal_deaths(D).max())
    lo, hi = float(lens.min()), float(lens.max())
    width = (hi - lo) / (intervals - (intervals - 1) * overlap)
    step = width * (1 - overlap)
    nodes, interval = [], []
    for k in range(intervals):
        a = lo + k * step
        b = a + width
        idx = np.nonzero((lens >= a - 1e-12) & (lens <= b + 1e-12))[0]
        if len(idx) == 0:
            continue
        lab = single_linkage(D[np.ix_(idx, idx)], eps)
        for c in range(lab.max() + 1):
            members = idx[lab == c]
            if len(members) >= min_size:
                nodes.append(members)
                interval.append(k)
    sets = [set(m.tolist()) for m in nodes]
    edges = [(i, j) for i in range(len(nodes)) for j in range(i + 1, len(nodes))
             if abs(interval[i] - interval[j]) == 1 and sets[i] & sets[j]]
    return MapperGraph(nodes, edges, interval, np.array([lens[m].mean() for m in nodes]))
