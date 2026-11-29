"""The regular tiling {p, q} of the hyperbolic plane: p-gons, q meeting at every corner.

Tile 0 is centred at 0 with its edge midpoints at angles 2 pi k / p and its corners halfway between, so edge k
runs from corner k-1 to corner k. Every tile t carries a Möbius map M[t] taking tile 0 onto it, and that map
also fixes the tile's own numbering of its edges: edge k of tile t is M[t] applied to edge k of tile 0.

Two maps generate everything:
    A  turns tile 0 by 2 pi / p about its centre,
    B  is the half-turn about the midpoint of edge 0, which swaps tile 0 with its neighbour across that edge.
So the neighbour of tile t across its edge k is M[t] A^k B, and in that frame the shared edge is edge 0.
When the same tile is reached another way its stored map differs by a turn, M[t] A^k B = M[u] A^j, and then
the shared edge is edge j of u. A, B satisfy A^p = B^2 = (AB)^q = 1 (up to sign), the orientation-preserving
(2, q, p) triangle group.

Tiles are generated breadth first, so layer = number of doors from tile 0, and deduplicated by their centres'
hyperboloid coordinates, read directly off the matrices so that even tiles far from 0 stay distinct.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import mobius as mb


def radii(p, q):
    """Inradius (centre to edge midpoint) and circumradius (centre to corner), as hyperbolic distances."""
    assert (p - 2) * (q - 2) > 4, "{p,q} must be hyperbolic"
    r_in = np.arccosh(np.cos(np.pi / q) / np.sin(np.pi / p))
    r_out = np.arccosh(1 / (np.tan(np.pi / p) * np.tan(np.pi / q)))
    return r_in, r_out


def generators(p, q):
    r_in, _ = radii(p, q)
    A = mb.rotation(2 * np.pi / p)
    B = mb.compose(mb.translation(2 * r_in), mb.rotation(np.pi))
    return A, B


class _Index:
    """Look points up by hyperboloid coordinates, on a grid coarse enough that rounding never splits a point."""

    def __init__(self, cell=0.05):
        self.cell = cell
        self.grid: dict[tuple[int, int], list[int]] = {}
        self.pts: list[tuple[float, float, float]] = []

    def _key(self, x, y):
        return int(np.floor(x / self.cell)), int(np.floor(y / self.cell))

    def find(self, x, y, t):
        i, j = self._key(x, y)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for n in self.grid.get((i + di, j + dj), ()):
                    px, py, pt = self.pts[n]
                    # relative tolerance: coordinates grow like e^distance
                    if abs(px - x) + abs(py - y) < 1e-7 * t:
                        return n
        return -1

    def add(self, x, y, t):
        n = len(self.pts)
        self.pts.append((x, y, t))
        self.grid.setdefault(self._key(x, y), []).append(n)
        return n


@dataclass
class Tiling:
    p: int
    q: int
    layers: int
    a: np.ndarray  # (n,) complex: M[t] = (a[t], b[t])
    b: np.ndarray
    layer: np.ndarray  # (n,) doors from tile 0
    nbr: np.ndarray  # (n, p) neighbour across each edge, -1 outside the generated region
    nbr_edge: np.ndarray  # (n, p) which edge of the neighbour is the shared one
    parent: np.ndarray  # (n,) the tile it was first reached from
    word: list = field(default_factory=list)  # (n,) list of (parent, edge) steps is implicit in parent/edge
    parent_edge: np.ndarray = None  # edge of the parent it was reached through

    @property
    def n(self):
        return len(self.a)

    @property
    def r_in(self):
        return radii(self.p, self.q)[0]

    @property
    def r_out(self):
        return radii(self.p, self.q)[1]

    def M(self, t):
        return self.a[t], self.b[t]

    def centres(self):
        return mb.origin_image((self.a, self.b))

    def corner_map(self, t, k):
        """Map taking 0 to corner k of tile t."""
        return mb.compose(self.M(t), mb.compose(mb.rotation((2 * k + 1) * np.pi / self.p), mb.translation(self.r_out)))

    def corners(self):
        """(n, p) corner positions in the disk."""
        p = self.p
        ang = (2 * np.arange(p) + 1) * np.pi / p
        v = np.tanh(self.r_out / 2) * np.exp(1j * ang)
        a, b = self.a[:, None], self.b[:, None]
        return mb.apply((a, b), v[None, :])

    def layer_counts(self):
        return np.bincount(self.layer, minlength=self.layers + 1)


def build(p=7, q=3, layers=6) -> Tiling:
    A, B = generators(p, q)
    Ak = [mb.rotation(2 * np.pi * k / p) for k in range(p)]
    steps = [mb.compose(Ak[k], B) for k in range(p)]
    a = [1 + 0j]
    b = [0j]
    layer = [0]
    parent = [-1]
    parent_edge = [-1]
    index = _Index()
    index.add(0.0, 0.0, 1.0)
    nbr = [[-1] * p]
    nbr_edge = [[-1] * p]
    frontier = [0]
    for depth in range(layers + 1):
        nxt = []
        for t in frontier:
            Mt = (a[t], b[t])
            for k in range(p):
                if nbr[t][k] >= 0:
                    continue
                m = mb.compose(Mt, steps[k])
                x, y, tt = mb.hyperboloid(m)
                u = index.find(x, y, tt)
                if u < 0:
                    if depth == layers:
                        continue  # would be outside the region
                    u = index.add(x, y, tt)
                    m = mb.normalize(m)
                    a.append(m[0])
                    b.append(m[1])
                    layer.append(depth + 1)
                    parent.append(t)
                    parent_edge.append(k)
                    nbr.append([-1] * p)
                    nbr_edge.append([-1] * p)
                    nbr[u][0] = t
                    nbr_edge[u][0] = k
                    nxt.append(u)
                    j = 0
                else:
                    # M[u]^-1 m is a turn A^j about the centre
                    rel = mb.compose(mb.inverse((a[u], b[u])), m)
                    assert abs(rel[1]) < 1e-6 * abs(rel[0]), "tiles out of register"
                    j = int(round(mb.rotation_angle(rel) / (2 * np.pi / p))) % p
                    nbr[u][j] = t
                    nbr_edge[u][j] = k
                nbr[t][k] = u
                nbr_edge[t][k] = j
        frontier = nxt
    return Tiling(p, q, layers, np.array(a), np.array(b), np.array(layer), np.array(nbr), np.array(nbr_edge),
                  np.array(parent), parent_edge=np.array(parent_edge))


def step_map(tiling: Tiling, k):
    """The map A^k B: from a tile's frame to its neighbour's frame across edge k."""
    p = tiling.p
    _, B = generators(p, tiling.q)
    return mb.compose(mb.rotation(2 * np.pi * k / p), B)


def corner_ids(tiling: Tiling):
    """(n, p) table naming each tile's corners, shared corners getting the same id, and their positions."""
    index = _Index()
    ids = np.full((tiling.n, tiling.p), -1)
    pos = []
    for t in range(tiling.n):
        for k in range(tiling.p):
            x, y, tt = mb.hyperboloid(tiling.corner_map(t, k))
            c = index.find(x, y, tt)
            if c < 0:
                c = index.add(x, y, tt)
                pos.append(mb.origin_image(tiling.corner_map(t, k)))
            ids[t, k] = c
    return ids, np.array(pos)
