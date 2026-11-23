"""Triangle meshes: storage, edges, uniform (red) refinement and newest-vertex bisection.

A mesh stores nodes (n, 2), counter-clockwise elements (m, 3), and boundary edges (k, 2) with an integer
tag each, so boundary conditions can be given per piece of the boundary. Tags survive refinement.

For bisection each element's refinement edge is the one opposite its first vertex: element [i, j, k] is
split at the midpoint of jk.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class Mesh:
    nodes: np.ndarray
    elems: np.ndarray
    bnd_edges: np.ndarray
    bnd_tags: np.ndarray
    # Optional maps tag -> function moving new boundary points onto a curved boundary.
    snap: dict[int, Callable[[np.ndarray], np.ndarray]] = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_elems(self) -> int:
        return len(self.elems)

    def areas(self) -> np.ndarray:
        a, b, c = (self.nodes[self.elems[:, i]] for i in range(3))
        return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))

    def diameters(self) -> np.ndarray:
        """Longest edge of each element."""
        P, E = self.nodes, self.elems
        return np.max([np.linalg.norm(P[E[:, i]] - P[E[:, (i + 1) % 3]], axis=1) for i in range(3)], axis=0)

    def h(self) -> float:
        return float(self.diameters().max())

    def boundary_nodes(self, tags=None) -> np.ndarray:
        """Indices of the nodes on boundary edges with any of `tags` (all boundary edges by default)."""
        e = self.bnd_edges if tags is None else self.bnd_edges[np.isin(self.bnd_tags, list(tags))]
        return np.unique(e)

    def quality(self) -> np.ndarray:
        """4√3 · area / (sum of squared edge lengths): 1 for an equilateral triangle, near 0 for a sliver."""
        P, E = self.nodes, self.elems
        s = sum(((P[E[:, i]] - P[E[:, (i + 1) % 3]]) ** 2).sum(1) for i in range(3))
        return 4 * np.sqrt(3) * self.areas() / s

    def copy(self) -> "Mesh":
        return Mesh(self.nodes.copy(), self.elems.copy(), self.bnd_edges.copy(), self.bnd_tags.copy(), dict(self.snap))


def edges(elems: np.ndarray):
    """Unique edges of a triangulation.

    Returns (E, elem_edges): E is (ne, 2) with E[:, 0] < E[:, 1]; elem_edges[t, i] is the edge opposite
    vertex i of element t."""
    local = np.stack([elems[:, [1, 2]], elems[:, [2, 0]], elems[:, [0, 1]]], axis=1)  # (m, 3, 2)
    flat = np.sort(local.reshape(-1, 2), axis=1)
    E, inv = np.unique(flat, axis=0, return_inverse=True)
    return E, inv.reshape(-1, 3)


def edge_lookup(E: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Index in E of each (unordered) pair; -1 where absent."""
    n = int(max(E.max(), pairs.max())) + 1
    keyE = E[:, 0].astype(np.int64) * n + E[:, 1]
    s = np.sort(pairs, 1)
    keyP = s[:, 0].astype(np.int64) * n + s[:, 1]
    order = np.argsort(keyE)
    pos = np.searchsorted(keyE[order], keyP)
    pos = np.minimum(pos, len(E) - 1)
    hit = keyE[order][pos] == keyP
    return np.where(hit, order[pos], -1)


def boundary_from_elems(elems: np.ndarray) -> np.ndarray:
    """Edges that belong to only one element, oriented as in that element (domain on the left)."""
    local = np.concatenate([elems[:, [0, 1]], elems[:, [1, 2]], elems[:, [2, 0]]])
    key = np.sort(local, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return local[cnt[inv.ravel()] == 1]


def _split_boundary(mesh: Mesh, E: np.ndarray, mid: np.ndarray):
    """Boundary edges after the edges with mid >= 0 are split at node mid."""
    idx = edge_lookup(E, mesh.bnd_edges)
    m = mid[idx]
    keep = m < 0
    a, b = mesh.bnd_edges[~keep, 0], mesh.bnd_edges[~keep, 1]
    new = np.concatenate([mesh.bnd_edges[keep], np.column_stack([a, m[~keep]]), np.column_stack([m[~keep], b])])
    tags = np.concatenate([mesh.bnd_tags[keep], mesh.bnd_tags[~keep], mesh.bnd_tags[~keep]])
    return new, tags


def _new_midpoints(mesh: Mesh, E: np.ndarray, which: np.ndarray):
    """Append midpoints of edges E[which]; return the new node array and mid (edge -> node index or -1)."""
    mid = np.full(len(E), -1, np.int64)
    pts = 0.5 * (mesh.nodes[E[which, 0]] + mesh.nodes[E[which, 1]])
    mid[which] = mesh.n_nodes + np.arange(len(which))
    if mesh.snap:
        # Move midpoints of curved boundary edges onto the curve.
        idx = edge_lookup(E, mesh.bnd_edges)
        for tag, fn in mesh.snap.items():
            on = idx[mesh.bnd_tags == tag]
            local = np.flatnonzero(np.isin(which, on))
            if len(local):
                pts[local] = fn(pts[local])
    return np.vstack([mesh.nodes, pts]), mid


def refine_uniform(mesh: Mesh) -> Mesh:
    """Red refinement: split every triangle into four by joining its edge midpoints. Halves h."""
    E, ee = edges(mesh.elems)
    nodes, mid = _new_midpoints(mesh, E, np.arange(len(E)))
    t = mesh.elems
    m0, m1, m2 = mid[ee[:, 0]], mid[ee[:, 1]], mid[ee[:, 2]]  # opposite vertices 0, 1, 2
    elems = np.concatenate([
        np.column_stack([t[:, 0], m2, m1]),
        np.column_stack([m2, t[:, 1], m0]),
        np.column_stack([m1, m0, t[:, 2]]),
        np.column_stack([m0, m1, m2]),
    ])
    bnd, tags = _split_boundary(mesh, E, mid)
    return Mesh(nodes, elems, bnd, tags, mesh.snap)


def label_longest_edge(mesh: Mesh) -> Mesh:
    """Rotate each element so its longest edge is its refinement edge (opposite vertex 0)."""
    P, t = mesh.nodes, mesh.elems
    L = np.stack([np.linalg.norm(P[t[:, (i + 1) % 3]] - P[t[:, (i + 2) % 3]], axis=1) for i in range(3)], 1)
    r = np.argmax(L, 1)
    rows = np.arange(len(t))[:, None]
    out = mesh.copy()
    out.elems = t[rows, (r[:, None] + np.arange(3)) % 3]
    return out


def bisect(mesh: Mesh, marked) -> Mesh:
    """Newest-vertex bisection of the marked elements, plus whatever is needed to keep the mesh conforming.

    Closure: if any edge of an element is to be split, its refinement edge must be split too. After that,
    each element with its refinement edge split is bisected, and each child is bisected again if its own
    refinement edge (one of the parent's other two edges) was split. Two passes always finish the job."""
    t = mesh.elems
    E, ee = edges(t)
    split = np.zeros(len(E), bool)
    split[ee[np.asarray(marked), 0]] = True
    while True:
        need = split[ee].any(1) & ~split[ee[:, 0]]
        if not need.any():
            break
        split[ee[need, 0]] = True
    nodes, mid = _new_midpoints(mesh, E, np.flatnonzero(split))

    def pass_(elems):
        Eidx = edge_lookup(E, elems[:, [1, 2]])
        m = np.where(Eidx >= 0, mid[np.maximum(Eidx, 0)], -1)
        go = m >= 0
        i, j, k = elems[go, 0], elems[go, 1], elems[go, 2]
        kids = np.concatenate([np.column_stack([m[go], i, j]), np.column_stack([m[go], k, i])])
        return np.concatenate([elems[~go], kids])

    elems = pass_(pass_(t))
    bnd, tags = _split_boundary(mesh, E, mid)
    return Mesh(nodes, elems, bnd, tags, mesh.snap)
