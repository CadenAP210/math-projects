"""Convex hull by Andrew's monotone chain.

Sort the points by x (then y), sweep left to right building the lower hull, then right to left for the upper
hull. A point is popped while the last two kept points and the new one fail to turn strictly left, so collinear
points on the hull's edges are left out and every returned vertex is a true corner. O(n log n) for the sort,
O(n) for the sweeps, and the only arithmetic is the orientation predicate.
"""

from __future__ import annotations

import numpy as np

from .predicates import Predicates


def convex_hull(points, exact: bool = True) -> list[int]:
    """Indices of the hull's corners, counterclockwise, starting from the point with the smallest (x, y).
    Duplicate points are reported once. If the distinct points are all collinear (or fewer than three), the
    result is the two extreme points, or the single point."""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if n == 0:
        return []
    pred = Predicates(pts[:, 0], pts[:, 1], exact=exact)
    order = sorted(range(n), key=lambda i: (pred.x[i], pred.y[i]))
    uniq = [order[0]]
    for i in order[1:]:
        j = uniq[-1]
        if pred.x[i] != pred.x[j] or pred.y[i] != pred.y[j]:
            uniq.append(i)
    if len(uniq) <= 2:
        return uniq

    def chain(seq):
        out: list[int] = []
        for i in seq:
            while len(out) >= 2 and pred.orient(out[-2], out[-1], i) <= 0:
                out.pop()
            out.append(i)
        return out

    lower = chain(uniq)
    upper = chain(reversed(uniq))
    hull = lower[:-1] + upper[:-1]
    return hull if len(hull) >= 2 else uniq[:1] + uniq[-1:]


def is_convex_polygon(points, cycle, exact: bool = True) -> bool:
    """True when every consecutive triple of `cycle` turns strictly left."""
    pts = np.asarray(points, dtype=float)
    pred = Predicates(pts[:, 0], pts[:, 1], exact=exact)
    m = len(cycle)
    return m >= 3 and all(pred.orient(cycle[i], cycle[(i + 1) % m], cycle[(i + 2) % m]) > 0 for i in range(m))


def contains_all(points, cycle) -> bool:
    """True when no point lies strictly outside the counterclockwise polygon `cycle` (exact arithmetic)."""
    pts = np.asarray(points, dtype=float)
    pred = Predicates(pts[:, 0], pts[:, 1], exact=True)
    m = len(cycle)
    for p in range(len(pts)):
        for k in range(m):
            if pred.orient(cycle[k], cycle[(k + 1) % m], p) < 0:
                return False
    return True
