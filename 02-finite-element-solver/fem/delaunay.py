"""Bowyer–Watson Delaunay triangulation.

Points are inserted one at a time. Each insertion removes every triangle whose circumcircle contains the new
point (the "cavity"), then joins the new point to the cavity's boundary. The search for the cavity is a
vectorised test against all live triangles, which is simple and fast enough for the few thousand points a
starting mesh needs; refinement does the rest.
"""

from __future__ import annotations

import numpy as np


def orient(a, b, c):
    """Twice the signed area of triangle abc: positive when counter-clockwise. Works row-wise on arrays."""
    return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])


def circumcircles(P, T):
    """Centres and squared radii of the circumcircles of triangles T (indices into P)."""
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    bx, by = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    cx, cy = c[:, 0] - a[:, 0], c[:, 1] - a[:, 1]
    d = 2.0 * (bx * cy - by * cx)
    b2, c2 = bx * bx + by * by, cx * cx + cy * cy
    ux = (cy * b2 - by * c2) / d
    uy = (bx * c2 - cx * b2) / d
    return np.column_stack([a[:, 0] + ux, a[:, 1] + uy]), ux * ux + uy * uy


def delaunay(points) -> np.ndarray:
    """Delaunay triangles of `points`, as an (m, 3) array of counter-clockwise index triples.

    Duplicate points are ignored (they never appear in a triangle). Because the enclosing triangle is finite,
    a few slivers on the convex hull can be missing; edges whose diametral circle is empty (the boundary
    segments the mesher produces) are always present."""
    pts = np.asarray(points, float)
    n = len(pts)
    if n < 3:
        return np.zeros((0, 3), int)
    lo, hi = pts.min(0), pts.max(0)
    centre, span = (lo + hi) / 2, max(float((hi - lo).max()), 1e-12)
    # A triangle large enough that every point is well inside it; removed at the end.
    s = 50.0 * span
    big = centre + np.array([[-s, -s], [s, -s], [0.0, s]])
    P = np.vstack([pts, big])

    cap = 8 * n + 16
    T = np.zeros((cap, 3), np.int64)
    C = np.zeros((cap, 2))
    R2 = np.zeros(cap)
    alive = np.zeros(cap, bool)
    T[0] = [n, n + 1, n + 2]
    C[:1], R2[:1] = circumcircles(P, T[:1])
    alive[0] = True
    m = 1

    # Inserting in a spatially coherent order keeps cavities small.
    order = np.lexsort((pts[:, 1], np.round((pts[:, 0] - lo[0]) / (span / max(int(np.sqrt(n)), 1)))))
    for i in order:
        p = P[i]
        live = np.flatnonzero(alive[:m])
        d2 = ((C[live] - p) ** 2).sum(1)
        bad = live[d2 < R2[live] * (1 - 1e-12)]
        if len(bad) == 0:
            continue  # a duplicate of a point already inserted
        if len(bad) > 1:
            bad = _connected(P, T, bad, p, n + 3)
        tb = T[bad]
        edges = np.concatenate([tb[:, [0, 1]], tb[:, [1, 2]], tb[:, [2, 0]]])
        key = np.sort(edges, 1)
        _, inv, cnt = np.unique(key[:, 0] * (n + 3) + key[:, 1], return_inverse=True, return_counts=True)
        rim = edges[cnt[inv] == 1]  # cavity boundary, still oriented counter-clockwise
        new = np.column_stack([rim, np.full(len(rim), i)])
        if np.any(orient(P[new[:, 0]], P[new[:, 1]], P[new[:, 2]]) <= 0):
            raise ValueError(f"degenerate cavity inserting point {i} at {p.tolist()}")
        alive[bad] = False
        k = len(new)
        if m + k > cap:
            grow = max(cap, k)
            T = np.vstack([T, np.zeros((grow, 3), np.int64)])
            C = np.vstack([C, np.zeros((grow, 2))])
            R2 = np.concatenate([R2, np.zeros(grow)])
            alive = np.concatenate([alive, np.zeros(grow, bool)])
            cap += grow
        T[m:m + k] = new
        C[m:m + k], R2[m:m + k] = circumcircles(P, new)
        alive[m:m + k] = True
        m += k
        if m > 0.75 * cap:  # compact the dead triangles away
            keep = np.flatnonzero(alive[:m])
            T[: len(keep)], C[: len(keep)], R2[: len(keep)] = T[keep], C[keep], R2[keep]
            alive[:] = False
            alive[: len(keep)] = True
            m = len(keep)

    out = T[:m][alive[:m]]
    return out[(out < n).all(1)]


def _connected(P, T, bad, p, base):
    """The part of the cavity connected to the triangle that contains p.

    In exact arithmetic the cavity is always connected; with rounding, a far triangle whose circle passes
    within 1e-12 of p can be flagged too, and joining p to it would fold the mesh."""
    tb = T[bad]
    a, b, c = P[tb[:, 0]], P[tb[:, 1]], P[tb[:, 2]]
    inside = np.minimum(np.minimum(orient(a, b, p), orient(b, c, p)), orient(c, a, p))
    start = int(np.argmax(inside))
    owners: dict[int, list[int]] = {}
    for j, (x, y, z) in enumerate(tb.tolist()):
        for u, v in ((x, y), (y, z), (z, x)):
            owners.setdefault(min(u, v) * base + max(u, v), []).append(j)
    seen = {start}
    stack = [start]
    while stack:
        j = stack.pop()
        x, y, z = tb[j].tolist()
        for u, v in ((x, y), (y, z), (z, x)):
            for k in owners[min(u, v) * base + max(u, v)]:
                if k not in seen:
                    seen.add(k)
                    stack.append(k)
    return bad[sorted(seen)]
