"""Delaunay triangulation by Bowyer–Watson insertion, with ghost triangles and exact predicates.

Each new point p deletes every triangle whose circumcircle contains it (the cavity) and connects p to the
cavity's boundary. The cavity is star-shaped from p, so the new triangles never overlap, and every triangle
that survives still has an empty circumcircle.

Outside the convex hull there is one extra vertex, the ghost, at infinity. Each hull edge gets a ghost triangle
on its outer side, so every edge has a triangle on both sides and points
outside the hull need no special case. A ghost triangle's "circumcircle" is the open half-plane beyond its hull
edge, plus the open edge itself (Shewchuk's convention); with that rule the same cavity code inserts points
inside and outside the hull. There is no super-triangle, so the hull comes out exactly convex.

Storage is flat: `tv[t]` lists triangle t's vertices counterclockwise (the ghost, index −1, always last) and
`tn[t][i]` is the triangle across the edge opposite vertex i. Deleted slots are reused.

Constrained edges (the stretch goal) are inserted with `insert_segment`: the triangles the segment crosses are
removed and the two holes on either side are retriangulated, each by Anglada's recursive rule. Later point
insertions never grow a cavity across a constrained edge, which is exactly what keeps a constrained Delaunay
triangulation constrained Delaunay.
"""

from __future__ import annotations

import numpy as np

from .predicates import Predicates

GHOST = -1


class GeometryError(RuntimeError):
    """The triangulation became inconsistent. Only happens with floating-point predicates."""


def hilbert_order(xs: np.ndarray, ys: np.ndarray, bits: int = 16) -> np.ndarray:
    """Indices sorting the points along a Hilbert curve, so consecutive points are near each other."""
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    span = max(x1 - x0, y1 - y0) or 1.0
    side = (1 << bits) - 1
    x = np.clip(((xs - x0) / span * side).astype(np.int64), 0, side)
    y = np.clip(((ys - y0) / span * side).astype(np.int64), 0, side)
    d = np.zeros(len(xs), dtype=np.int64)
    s = 1 << (bits - 1)
    while s > 0:
        rx = (x & s) > 0
        ry = (y & s) > 0
        d += s * s * ((3 * rx) ^ ry)
        # Rotate the quadrant so the curve stays continuous.
        flip = ~ry
        swap_x = flip & rx
        x = np.where(swap_x, side - x, x)
        y = np.where(swap_x, side - y, y)
        x, y = np.where(flip, y, x), np.where(flip, x, y)
        s >>= 1
    return np.argsort(d, kind="stable")


def brio_order(xs: np.ndarray, ys: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Biased randomized insertion order (Amenta, Choi and Rote): random rounds of doubling size, each sorted
    along a Hilbert curve. Random enough for the expected-case bound, local enough for short walks."""
    n = len(xs)
    perm = rng.permutation(n)
    rounds = []
    end = n
    while end > 0:
        start = end // 2 if end > 64 else 0
        rounds.append(perm[start:end])
        end = start
    out = []
    for r in reversed(rounds):
        out.append(r[hilbert_order(xs[r], ys[r])])
    return np.concatenate(out)


class Delaunay:
    def __init__(self, points=None, exact: bool = True, seed: int = 0, order: str = "brio"):
        self.x: list[float] = []
        self.y: list[float] = []
        self.pred = Predicates([], [], exact=exact)
        self.pred.x, self.pred.y = self.x, self.y  # share the coordinate lists
        self.exact = exact
        self.tv: list[list[int] | None] = []
        self.tn: list[list[int]] = []
        self.free: list[int] = []
        self.vt: list[int] = []  # an incident triangle per vertex, −1 before it is triangulated
        self.constrained: set[tuple[int, int]] = set()
        self.last = -1  # a live real triangle, where the next walk starts
        self.pending: list[int] = []  # vertices waiting for the first non-collinear triple
        self.duplicate_of: dict[int, int] = {}
        self._seed = (seed * 2654435761 + 1) & 0xFFFFFFFF
        self.walk_steps = 0
        self.created: list[int] = []  # triangles made by the last operation
        if points is not None:
            pts = np.asarray(points, dtype=float).reshape(-1, 2)
            if order == "brio" and len(pts) > 1:
                seq = brio_order(pts[:, 0], pts[:, 1], np.random.default_rng(seed))
            elif order == "hilbert" and len(pts) > 1:
                seq = hilbert_order(pts[:, 0], pts[:, 1])
            else:
                seq = np.arange(len(pts))
            for x, y in pts:
                self._add_vertex(float(x), float(y))
            for i in seq:
                self._insert_index(int(i))

    # ------------------------------------------------------------------------------------------ bookkeeping

    def _rand3(self) -> int:
        self._seed = (self._seed * 1103515245 + 12345) & 0x7FFFFFFF
        return (self._seed >> 16) % 3

    def _add_vertex(self, x: float, y: float) -> int:
        self.x.append(x)
        self.y.append(y)
        self.vt.append(-1)
        return len(self.x) - 1

    def _new(self, verts, nbrs) -> int:
        if self.free:
            t = self.free.pop()
            self.tv[t] = verts
            self.tn[t] = nbrs
        else:
            t = len(self.tv)
            self.tv.append(verts)
            self.tn.append(nbrs)
        return t

    def _kill(self, t: int):
        self.tv[t] = None
        self.free.append(t)

    def _point_in_segment(self, a: int, b: int, p: int) -> bool:
        """For collinear a, b, p: is p strictly between a and b?"""
        x, y = self.x, self.y
        if x[a] != x[b]:
            return min(x[a], x[b]) < x[p] < max(x[a], x[b])
        return min(y[a], y[b]) < y[p] < max(y[a], y[b])

    def _in_circle(self, t: int, p: int) -> bool:
        a, b, c = self.tv[t]
        if c == GHOST:
            o = self.pred.orient(a, b, p)
            return o > 0 or (o == 0 and self._point_in_segment(a, b, p))
        return self.pred.incircle(a, b, c, p) > 0

    # ------------------------------------------------------------------------------------------ insertion

    def insert(self, x: float, y: float) -> int:
        """Insert one point and return its vertex index (or the index of an existing identical point)."""
        i = self._add_vertex(float(x), float(y))
        return self._insert_index(i)

    def _insert_index(self, p: int) -> int:
        self.created = []
        if self.last < 0:
            return self._start(p)
        t = self._locate(p)
        a, b, c = self.tv[t]
        if c != GHOST:
            for v in (a, b, c):
                if self.x[v] == self.x[p] and self.y[v] == self.y[p]:
                    self.duplicate_of[p] = v
                    return v
        self._cavity_insert(p, t)
        return p

    def _start(self, p: int) -> int:
        """Collect points until three are not collinear, then build the first triangle and insert the rest."""
        for q in self.pending:
            if self.x[q] == self.x[p] and self.y[q] == self.y[p]:
                self.duplicate_of[p] = q
                return q
        self.pending.append(p)
        if len(self.pending) < 3:
            return p
        a, b = self.pending[0], self.pending[1]
        o = self.pred.orient(a, b, p)
        if o == 0:
            return p
        if o < 0:
            a, b = b, a
        # Real triangle (a, b, p). Its edges b→p, p→a and a→b border ghosts g0, g1, g2, each holding its edge
        # reversed.
        t = self._new([a, b, p], [-1, -1, -1])
        g0 = self._new([p, b, GHOST], [-1, -1, t])
        g1 = self._new([a, p, GHOST], [-1, -1, t])
        g2 = self._new([b, a, GHOST], [-1, -1, t])
        self.tn[t] = [g0, g1, g2]
        # Ghost (u, v, G): neighbor opposite u is across v→G, opposite v is across G→u.
        # g0 = (p, b, G): across b→G is the ghost whose u is b, i.e. g2 = (b, a, G); across G→p is g1 = (a, p, G).
        self.tn[g0] = [g2, g1, t]
        self.tn[g1] = [g0, g2, t]  # g1 = (a, p, G): across p→G is g0 (u = p), across G→a is g2 (v = a)
        self.tn[g2] = [g1, g0, t]  # g2 = (b, a, G): across a→G is g1 (u = a), across G→b is g0 (v = b)
        for v in (a, b, p):
            self.vt[v] = t
        self.last = t
        self.created = [t, g0, g1, g2]
        rest = [q for q in self.pending if q not in (a, b, p)]
        self.pending = []
        for q in rest:
            self._insert_index(q)
        return p

    def _locate(self, p: int) -> int:
        """Walk from the last triangle towards p, crossing any edge that has p strictly on its far side. Returns a
        real triangle containing p (possibly on its boundary) or the ghost triangle beyond the hull edge crossed."""
        t = self.last
        tv, tn, orient = self.tv, self.tn, self.pred.orient
        limit = 4 * len(tv) + 64
        for _ in range(limit):
            v = tv[t]
            if v[2] == GHOST:
                return t
            r = self._rand3()
            for k in range(3):
                i = (r + k) % 3
                if orient(v[(i + 1) % 3], v[(i + 2) % 3], p) < 0:
                    t = tn[t][i]
                    self.walk_steps += 1
                    break
            else:
                return t
        raise GeometryError("point location did not terminate")

    def _cavity_insert(self, p: int, t0: int):
        tv, tn = self.tv, self.tn
        inset = {t0}
        stack = [t0]
        cavity = [t0]
        boundary = []
        constrained = self.constrained
        while stack:
            t = stack.pop()
            v = tv[t]
            for i in range(3):
                n = tn[t][i]
                if n in inset:
                    continue
                a, b = v[(i + 1) % 3], v[(i + 2) % 3]
                if constrained and (min(a, b), max(a, b)) in constrained:
                    if a != GHOST and b != GHOST and self.pred.orient(a, b, p) == 0:
                        raise ValueError("a point on a constrained segment would have to split it")
                    boundary.append((a, b, n))
                elif self._in_circle(n, p):
                    inset.add(n)
                    stack.append(n)
                    cavity.append(n)
                else:
                    boundary.append((a, b, n))
        if len(boundary) != len(cavity) + 2:
            raise GeometryError("cavity is not a disk")
        first: dict[int, int] = {}
        ends: dict[int, int] = {}
        made = []
        for t in cavity:
            self._kill(t)
        for a, b, n in boundary:
            if a in first:
                raise GeometryError("cavity boundary is not a simple cycle")
            nt = self._new([a, b, p], [-1, -1, n])
            first[a] = nt
            ends[b] = nt
            made.append(nt)
            # Point the outside triangle back at the new one.
            nv = tv[n]
            for j in range(3):
                if nv[j] != a and nv[j] != b:
                    tn[n][j] = nt
                    break
        real = -1
        for nt in made:
            a, b, _ = tv[nt]
            nb = tn[nt]
            nb[0] = first[b]
            nb[1] = ends[a]
            if a == GHOST:  # (G, b, p) → (b, p, G)
                tv[nt] = [b, p, GHOST]
                tn[nt] = [nb[1], nb[2], nb[0]]
            elif b == GHOST:  # (a, G, p) → (p, a, G)
                tv[nt] = [p, a, GHOST]
                tn[nt] = [nb[2], nb[0], nb[1]]
            else:
                real = nt
        if real < 0:
            raise GeometryError("insertion created no real triangle")
        self.last = real
        self.created = made
        # Every vertex of the new triangles gets a live incident triangle, a real one where there is one.
        for nt in made:
            if tv[nt][2] == GHOST:
                for v in tv[nt][:2]:
                    self.vt[v] = nt
        for nt in made:
            if tv[nt][2] != GHOST:
                for v in tv[nt]:
                    self.vt[v] = nt

    # ------------------------------------------------------------------------------------------ queries

    def live(self):
        return [t for t, v in enumerate(self.tv) if v is not None]

    def real_triangles(self) -> list[int]:
        return [t for t, v in enumerate(self.tv) if v is not None and v[2] != GHOST]

    @property
    def triangles(self) -> np.ndarray:
        ts = self.real_triangles()
        return np.array([self.tv[t] for t in ts], dtype=np.int64).reshape(-1, 3)

    @property
    def points(self) -> np.ndarray:
        return np.column_stack([self.x, self.y]) if self.x else np.zeros((0, 2))

    def neighbors(self) -> np.ndarray:
        """Like scipy's: for each triangle in `triangles`, the index of the triangle opposite each vertex, or −1."""
        ts = self.real_triangles()
        index = {t: k for k, t in enumerate(ts)}
        return np.array([[index.get(n, -1) for n in self.tn[t]] for t in ts], dtype=np.int64).reshape(-1, 3)

    def hull(self) -> list[int]:
        """Hull vertices counterclockwise (every vertex on the hull boundary, including ones in the middle of a
        straight hull edge). For collinear input: the distinct points sorted along the line."""
        ghosts = [t for t, v in enumerate(self.tv) if v is not None and v[2] == GHOST]
        if not ghosts:
            pts = sorted(set(self.pending) - set(self.duplicate_of), key=lambda i: (self.x[i], self.y[i]))
            return pts
        # Ghost (u, v, G) holds hull edge v→u counterclockwise. Follow edges.
        nxt = {}
        for g in ghosts:
            u, v, _ = self.tv[g]
            nxt[v] = u
        start = min(nxt, key=lambda i: (self.x[i], self.y[i]))
        out = [start]
        cur = nxt[start]
        while cur != start:
            out.append(cur)
            cur = nxt[cur]
        return out

    def edges(self) -> np.ndarray:
        es = set()
        for t in self.real_triangles():
            a, b, c = self.tv[t]
            for u, w in ((a, b), (b, c), (c, a)):
                es.add((min(u, w), max(u, w)))
        if not es and len(self.pending) >= 2:
            h = self.hull()
            es = {(min(u, w), max(u, w)) for u, w in zip(h, h[1:])}
        return np.array(sorted(es), dtype=np.int64).reshape(-1, 2)

    def vertex_neighbors(self) -> list[list[int]]:
        """Delaunay neighbors of every vertex (empty for duplicates)."""
        nb: list[set[int]] = [set() for _ in self.x]
        for u, w in self.edges():
            nb[u].add(int(w))
            nb[w].add(int(u))
        return [sorted(s) for s in nb]

    # ------------------------------------------------------------------------------------------ checks

    def check(self) -> list[str]:
        """Structural problems, using exact predicates whatever the triangulation was built with."""
        exact = Predicates(self.x, self.y, exact=True)
        problems = []
        for t, v in enumerate(self.tv):
            if v is None:
                continue
            if v[2] != GHOST and exact.orient(*v) <= 0:
                problems.append(f"triangle {t} is not counterclockwise")
            for i in range(3):
                n = self.tn[t][i]
                if n < 0 or self.tv[n] is None:
                    problems.append(f"triangle {t} has a dangling neighbor")
                    continue
                a, b = v[(i + 1) % 3], v[(i + 2) % 3]
                nv = self.tv[n]
                ok = any(nv[(j + 1) % 3] == b and nv[(j + 2) % 3] == a and self.tn[n][j] == t for j in range(3))
                if not ok:
                    problems.append(f"triangles {t} and {n} disagree about their shared edge")
        return problems

    def euler(self) -> tuple[int, int, int]:
        """(V, E, F) of the planar graph, counting the outer face. V − E + F = 2 for a valid triangulation."""
        es = self.edges()
        V = len(set(es.ravel().tolist())) if len(es) else len(self.x) - len(self.duplicate_of)
        E = len(es)
        F = len(self.real_triangles()) + 1
        return V, E, F

    def locally_delaunay(self) -> bool:
        """Every unconstrained interior edge passes the in-circle test (exactly). By Delaunay's lemma this
        implies every triangle's circumcircle is empty of vertices it can see."""
        exact = Predicates(self.x, self.y, exact=True)
        for t in self.real_triangles():
            a, b, c = self.tv[t]
            for i in range(3):
                n = self.tn[t][i]
                nv = self.tv[n]
                if nv[2] == GHOST:
                    continue
                u, w = self.tv[t][(i + 1) % 3], self.tv[t][(i + 2) % 3]
                if (min(u, w), max(u, w)) in self.constrained:
                    continue
                d = next(x for x in nv if x != u and x != w)
                if exact.incircle(a, b, c, d) > 0:
                    return False
        return True

    # ------------------------------------------------------------------------------------------ constraints

    def _edge_triangle(self, a: int, b: int) -> int:
        """The live triangle with directed edge a→b, or −1."""
        for t in self._around(a):
            v = self.tv[t]
            i = v.index(a)
            if v[(i + 1) % 3] == b:
                return t
        return -1

    def _around(self, a: int) -> list[int]:
        """All triangles (ghosts included) around vertex a, in counterclockwise order."""
        start = self.vt[a]
        if start < 0 or self.tv[start] is None or a not in self.tv[start]:
            start = next(t for t, v in enumerate(self.tv) if v is not None and a in v)
        out = [start]
        t = start
        while True:
            v = self.tv[t]
            i = v.index(a)
            # Counterclockwise around a: cross the edge from v[i+2] to a, which is opposite v[i+1].
            t = self.tn[t][(i + 1) % 3]
            if t == start:
                return out
            out.append(t)
            if len(out) > len(self.tv):
                raise GeometryError("vertex star does not close")

    def insert_segment(self, a: int, b: int):
        """Make a–b an edge of the triangulation and mark it constrained. Segments may meet only at shared
        endpoints; a vertex lying exactly on the segment splits it in two."""
        a, b = self.duplicate_of.get(a, a), self.duplicate_of.get(b, b)
        if a == b:
            return
        self.created = []
        while a != b:
            a = self._insert_segment_from(a, b)

    def _insert_segment_from(self, a: int, b: int) -> int:
        """Insert as much of a→b as reaches the first vertex on it; return that vertex."""
        key = (min(a, b), max(a, b))
        if self._edge_triangle(a, b) >= 0:
            self.constrained.add(key)
            return b
        orient = self.pred.orient
        # Find the triangle around a whose far edge the segment crosses, or a vertex on the segment.
        start = -1
        for t in self._around(a):
            v = self.tv[t]
            if v[2] == GHOST:
                continue
            i = v.index(a)
            u, w = v[(i + 1) % 3], v[(i + 2) % 3]
            ou, ow = orient(a, b, u), orient(a, b, w)
            if ou == 0 and self._towards(a, b, u):
                self.constrained.add((min(a, u), max(a, u)))
                return u
            if ou < 0 < ow:
                start = t
                left, right = w, u
                break
        if start < 0:
            raise GeometryError("no triangle around the segment's start")
        removed = [start]
        upper = [left]  # left of a→b, in order
        lower = [right]
        t = start
        while True:
            if (min(left, right), max(left, right)) in self.constrained:
                raise ValueError("constrained segments cross")
            v = self.tv[t]
            # Cross edge (right, left): it is the edge opposite the vertex of t that is neither.
            j = next(k for k in range(3) if v[k] != left and v[k] != right)
            t = self.tn[t][j]
            removed.append(t)
            nv = self.tv[t]
            c = next(x for x in nv if x != left and x != right)
            if c == b:
                break
            oc = orient(a, b, c)
            if oc == 0:
                b = c  # finish at the vertex on the segment; the caller continues from it
                break
            if oc > 0:
                upper.append(c)
                left = c
            else:
                lower.append(c)
                right = c
        boundary = {}
        rs = set(removed)
        for t in removed:
            v = self.tv[t]
            for i in range(3):
                n = self.tn[t][i]
                if n not in rs:
                    boundary[(v[(i + 1) % 3], v[(i + 2) % 3])] = n
        for t in removed:
            self._kill(t)
        new = []
        self._fill(a, b, upper, new)
        self._fill(b, a, lower[::-1], new)
        self._link(new, boundary)
        self.constrained.add((min(a, b), max(a, b)))
        self.created = new
        self.last = new[0]
        return b

    def _towards(self, a: int, b: int, u: int) -> bool:
        """For u collinear with a→b: does u lie on the ray from a through b (not behind a)?"""
        dx, dy = self.x[b] - self.x[a], self.y[b] - self.y[a]
        ux, uy = self.x[u] - self.x[a], self.y[u] - self.y[a]
        return (dx * ux > 0) or (dy * uy > 0)

    def _fill(self, u: int, w: int, chain: list[int], out: list[int]):
        """Triangulate the pseudo-polygon u → chain → w (chain on the left of u→w) Delaunay-wise (Anglada)."""
        if not chain:
            return
        k = 0
        for j in range(1, len(chain)):
            if self.pred.incircle(u, w, chain[k], chain[j]) > 0:
                k = j
        c = chain[k]
        out.append(self._new([u, w, c], [-1, -1, -1]))
        self._fill(u, c, chain[:k], out)
        self._fill(c, w, chain[k + 1:], out)

    def _link(self, new: list[int], boundary: dict):
        edge = {}
        for t in new:
            v = self.tv[t]
            for i in range(3):
                edge[(v[(i + 1) % 3], v[(i + 2) % 3])] = (t, i)
        for t in new:
            v = self.tv[t]
            for i in range(3):
                u, w = v[(i + 1) % 3], v[(i + 2) % 3]
                if (w, u) in edge:
                    self.tn[t][i] = edge[(w, u)][0]
                else:
                    n = boundary[(u, w)]
                    self.tn[t][i] = n
                    nv = self.tv[n]
                    j = next(k for k in range(3) if nv[k] != u and nv[k] != w)
                    self.tn[n][j] = t
            for x in v:
                self.vt[x] = t

    def domain(self, rule: str = "evenodd") -> np.ndarray:
        """Which of `triangles` lie inside the region bounded by the constrained segments: flood fill from the
        hull, counting constrained edges crossed (inside = odd)."""
        ts = self.real_triangles()
        depth = {}
        frontier = []
        for t in ts:
            for i in range(3):
                if self.tv[self.tn[t][i]][2] == GHOST:
                    v = self.tv[t]
                    u, w = v[(i + 1) % 3], v[(i + 2) % 3]
                    d = 1 if (min(u, w), max(u, w)) in self.constrained else 0
                    if t not in depth or d < depth[t]:
                        depth[t] = d
        # 0–1 breadth-first search: crossing an ordinary edge costs 0, a constrained one 1.
        from collections import deque

        dq = deque(sorted(depth, key=depth.get))
        while dq:
            t = dq.popleft()
            v = self.tv[t]
            for i in range(3):
                n = self.tn[t][i]
                if self.tv[n][2] == GHOST:
                    continue
                u, w = v[(i + 1) % 3], v[(i + 2) % 3]
                cost = 1 if (min(u, w), max(u, w)) in self.constrained else 0
                nd = depth[t] + cost
                if n not in depth or nd < depth[n]:
                    depth[n] = nd
                    if cost:
                        dq.append(n)
                    else:
                        dq.appendleft(n)
        return np.array([depth.get(t, 0) % 2 == 1 for t in ts], dtype=bool)


def empty_circle_violations(points, triangles, chunk: int = 256) -> int:
    """How many (triangle, point) pairs have the point strictly inside the triangle's circumcircle. Vectorized
    floating point with Shewchuk's error bound; the few pairs the bound can't settle are decided exactly."""
    from .predicates import INCIRCLE_BOUND, incircle_exact

    pts = np.asarray(points, dtype=float)
    tris = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    bad = 0
    for s in range(0, len(tris), chunk):
        T = tris[s:s + chunk]
        a, b, c = (pts[T[:, k]][:, None, :] for k in range(3))
        d = pts[None, :, :]
        ad, bd, cd = a - d, b - d, c - d
        al, bl, cl = (v[..., 0] ** 2 + v[..., 1] ** 2 for v in (ad, bd, cd))
        t1, t2 = bd[..., 0] * cd[..., 1], cd[..., 0] * bd[..., 1]
        t3, t4 = cd[..., 0] * ad[..., 1], ad[..., 0] * cd[..., 1]
        t5, t6 = ad[..., 0] * bd[..., 1], bd[..., 0] * ad[..., 1]
        det = al * (t1 - t2) + bl * (t3 - t4) + cl * (t5 - t6)
        perm = (np.abs(t1) + np.abs(t2)) * al + (np.abs(t3) + np.abs(t4)) * bl + (np.abs(t5) + np.abs(t6)) * cl
        bound = INCIRCLE_BOUND * perm
        bad += int((det > bound).sum())
        for i, j in zip(*np.nonzero(np.abs(det) <= bound)):
            (ax, ay), (bx, by), (cx, cy) = pts[T[i]]
            bad += incircle_exact(ax, ay, bx, by, cx, cy, *pts[j]) > 0
    return bad
