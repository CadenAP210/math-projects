"""Step 5: a bounding volume hierarchy over triangles, with a NumPy and a Numba traversal.

Build: top-down, splitting each node where the surface area heuristic says a ray is least
likely to have to test both halves. A ray that hits a box hits a child box with probability
about area(child) / area(parent), so the expected cost of a split is
    C = sum over children of area(child) / area(parent) * triangles(child)
evaluated at 12 candidate planes per axis (binned SAH), against the cost of a leaf.

The tree is stored flat: box corners lo/hi, children left/right for inner nodes, and a
range first/count into the reordered triangle list for leaves (count > 0 marks a leaf).

Traversal, NumPy: many rays at once. A stack holds (node, the rays still interested in it);
each node's slab test keeps the rays whose segment [0, best t] enters its box, and leaves
run Moller-Trumbore on just those rays. Numba: the classic per-ray loop with a small stack,
nearer child first, compiled and run in parallel over rays. This is the hot loop the
renderer spends its time in.
"""

from __future__ import annotations

import numpy as np

from tracer.geometry import EPS, _mt_block

BINS = 12
LEAF_SIZE = 4
TRAVERSAL_COST = 1.0  # one box test, in units of one triangle test


def _area(lo, hi):
    e = np.maximum(hi - lo, 0.0)
    return 2.0 * (e[..., 0] * e[..., 1] + e[..., 1] * e[..., 2] + e[..., 2] * e[..., 0])


class BVH:
    def __init__(self, v0, v1, v2):
        self.v0 = np.asarray(v0, dtype=float)
        self.e1 = np.asarray(v1, dtype=float) - self.v0
        self.e2 = np.asarray(v2, dtype=float) - self.v0
        tri_lo = np.minimum(np.minimum(self.v0, v1), v2)
        tri_hi = np.maximum(np.maximum(self.v0, v1), v2)
        centroid = (tri_lo + tri_hi) / 2
        lo, hi, left, right, first, count = [], [], [], [], [], []
        order = np.arange(len(self.v0))
        # Explicit stack of (node index, slice of order): the tree can be deeper than Python's recursion limit allows.
        lo.append(tri_lo.min(axis=0))
        hi.append(tri_hi.max(axis=0))
        left.append(-1), right.append(-1), first.append(0), count.append(len(order))
        stack = [(0, 0, len(order))]
        while stack:
            node, start, end = stack.pop()
            ids = order[start:end]
            split = self._split(tri_lo[ids], tri_hi[ids], centroid[ids], lo[node], hi[node])
            if split is None:
                continue  # stays a leaf
            axis, plane = split
            mask = centroid[ids, axis] < plane
            ordered = np.concatenate([ids[mask], ids[~mask]])
            order[start:end] = ordered
            mid = start + int(mask.sum())
            kids = []
            for a, b in ((start, mid), (mid, end)):
                sub = order[a:b]
                lo.append(tri_lo[sub].min(axis=0))
                hi.append(tri_hi[sub].max(axis=0))
                left.append(-1), right.append(-1), first.append(a), count.append(b - a)
                kids.append(len(lo) - 1)
                stack.append((len(lo) - 1, a, b))
            left[node], right[node], count[node] = kids[0], kids[1], 0
        self.lo, self.hi = np.array(lo), np.array(hi)
        self.left, self.right = np.array(left), np.array(right)
        self.first, self.count = np.array(first), np.array(count)
        self.order = order
        # Triangles in leaf order, so a leaf's triangles are contiguous.
        self.tv0, self.te1, self.te2 = self.v0[order], self.e1[order], self.e2[order]
        self.stats = {"pair_tests": 0, "box_tests": 0}

    @staticmethod
    def _split(tlo, thi, cen, lo, hi):
        n = len(tlo)
        if n <= LEAF_SIZE:
            return None
        parent = _area(lo, hi)
        best = (n, None)  # leaf cost: n triangle tests
        for axis in range(3):
            cmin, cmax = cen[:, axis].min(), cen[:, axis].max()
            if cmax - cmin < 1e-12:
                continue
            b = np.minimum(((cen[:, axis] - cmin) / (cmax - cmin) * BINS).astype(int), BINS - 1)
            blo = np.full((BINS, 3), np.inf)
            bhi = np.full((BINS, 3), -np.inf)
            bcount = np.bincount(b, minlength=BINS)
            for k in range(BINS):
                sel = b == k
                if sel.any():
                    blo[k] = tlo[sel].min(axis=0)
                    bhi[k] = thi[sel].max(axis=0)
            for k in range(1, BINS):
                nl, nr = bcount[:k].sum(), bcount[k:].sum()
                if nl == 0 or nr == 0:
                    continue
                al = _area(blo[:k].min(axis=0), bhi[:k].max(axis=0))
                ar = _area(blo[k:].min(axis=0), bhi[k:].max(axis=0))
                cost = TRAVERSAL_COST + (al * nl + ar * nr) / parent
                if cost < best[0]:
                    best = (cost, (axis, cmin + (cmax - cmin) * k / BINS))
        if best[1] is None and n > 4 * LEAF_SIZE:
            # Every centroid shares a plane, or SAH prefers a leaf on a big node: split by count instead.
            axis = int(np.argmax(hi - lo))
            return axis, float(np.median(cen[:, axis])) + 1e-12
        return best[1]

    # Traversal

    def intersect(self, o, d, tmax=None, backend="numpy"):
        """Nearest hit per ray: (t, triangle index in the input order, u, v). inf and -1 on a miss."""
        if backend == "numba":
            from tracer import fast

            t, k, u, v = fast.intersect(self, o, d, tmax)
        else:
            t, k, u, v = self._traverse(o, d, tmax, any_hit=False)
        tri = np.where(k >= 0, self.order[np.maximum(k, 0)], -1)
        return t, tri, u, v

    def occluded(self, o, d, tmax, backend="numpy"):
        """Does anything lie on each ray closer than tmax? Shadow rays only need yes or no."""
        if backend == "numba":
            from tracer import fast

            return fast.occluded(self, o, d, tmax)
        t, *_ = self._traverse(o, d, tmax, any_hit=True)
        return np.isfinite(t)

    def _traverse(self, o, d, tmax, any_hit):
        n = len(o)
        best = np.full(n, np.inf) if tmax is None else np.asarray(tmax, dtype=float).copy()
        idx = np.full(n, -1)
        bu = np.zeros(n)
        bv = np.zeros(n)
        with np.errstate(divide="ignore"):
            inv = 1.0 / d
        stack = [(0, np.arange(n))]
        while stack:
            node, rays = stack.pop()
            if any_hit:
                rays = rays[idx[rays] < 0]
            if len(rays) == 0:
                continue
            self.stats["box_tests"] += len(rays)
            with np.errstate(invalid="ignore"):
                t1 = (self.lo[node] - o[rays]) * inv[rays]
                t2 = (self.hi[node] - o[rays]) * inv[rays]
            # fmin/fmax skip the NaN of 0 * inf, from a ray parallel to a slab and lying in its plane.
            near = np.fmax.reduce(np.fmin(t1, t2), axis=1)
            far = np.fmin.reduce(np.fmax(t1, t2), axis=1)
            inside = (near <= far) & (far > EPS) & (near < best[rays])
            rays = rays[inside]
            if len(rays) == 0:
                continue
            c = self.count[node]
            if c > 0:
                f = self.first[node]
                self.stats["pair_tests"] += len(rays) * c
                t, k, u, v = _mt_block(o[rays], d[rays], self.tv0[f : f + c], self.te1[f : f + c], self.te2[f : f + c])
                closer = t < best[rays]
                hit = rays[closer]
                best[hit] = t[closer]
                idx[hit] = f + k[closer]
                bu[hit] = u[closer]
                bv[hit] = v[closer]
            else:
                stack.append((self.right[node], rays))
                stack.append((self.left[node], rays))
        return np.where(idx >= 0, best, np.inf), idx, bu, bv


def numba_available() -> bool:
    try:
        import numba  # noqa: F401
    except ImportError:
        return False
    return True
