"""The Voronoi diagram as the dual of the Delaunay triangulation.

Each Delaunay triangle's circumcentre is a Voronoi vertex: it is equidistant from the triangle's three corners,
and because the circumcircle is empty, no other site is closer. Each Delaunay edge gives a Voronoi edge joining
the circumcentres of the two triangles on either side; a hull edge gives a ray, perpendicular to it and pointing
out of the hull.

For drawing and for Lloyd's method the cells are clipped to a box. The cell of site p is the set of points
closer to p than to any other site, and it is enough to compare p with its Delaunay neighbours, so a clipped
cell is the box cut down by one half-plane per neighbour.
"""

from __future__ import annotations

import numpy as np

from .delaunay import GHOST, Delaunay


def circumcenters(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Circumcentres of the triangles, computed relative to the first corner to limit cancellation."""
    a = points[triangles[:, 0]]
    b = points[triangles[:, 1]] - a
    c = points[triangles[:, 2]] - a
    d = 2 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    b2 = (b**2).sum(1)
    c2 = (c**2).sum(1)
    ux = (c[:, 1] * b2 - b[:, 1] * c2) / d
    uy = (b[:, 0] * c2 - c[:, 0] * b2) / d
    return a + np.column_stack([ux, uy])


def voronoi_edges(dt: Delaunay):
    """Finite Voronoi edges as (centre, centre) segments, and unbounded ones as (origin, unit direction) rays."""
    ts = dt.real_triangles()
    index = {t: k for k, t in enumerate(ts)}
    pts = dt.points
    tri = np.array([dt.tv[t] for t in ts], dtype=np.int64).reshape(-1, 3)
    cc = circumcenters(pts, tri) if len(tri) else np.zeros((0, 2))
    segments, rays = [], []
    for t in ts:
        v = dt.tv[t]
        for i in range(3):
            n = dt.tn[t][i]
            u, w = v[(i + 1) % 3], v[(i + 2) % 3]
            if dt.tv[n][2] == GHOST:
                e = pts[w] - pts[u]
                out = np.array([e[1], -e[0]])  # right of u→w, which is outside the hull
                rays.append((cc[index[t]], out / np.hypot(*out)))
            elif t < n:
                segments.append((cc[index[t]], cc[index[n]]))
    return np.array(segments).reshape(-1, 2, 2), rays, cc


def clip_halfplane(poly: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    """Keep the part of a convex polygon where normal · x ≤ offset (Sutherland–Hodgman, one plane)."""
    if len(poly) == 0:
        return poly
    s = poly @ normal - offset
    inside = s <= 0
    if inside.all():
        return poly
    if not inside.any():
        return poly[:0]
    out = []
    m = len(poly)
    for k in range(m):
        p, q = poly[k], poly[(k + 1) % m]
        sp, sq = s[k], s[(k + 1) % m]
        if sp <= 0:
            out.append(p)
        if (sp <= 0) != (sq <= 0):
            out.append(p + (q - p) * (sp / (sp - sq)))
    return np.array(out)


def box_polygon(box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def _clip(poly, nx, ny, off):
    """`clip_halfplane` on a list of (x, y) tuples: for small polygons plain Python beats NumPy's overhead."""
    out = []
    m = len(poly)
    for k in range(m):
        px, py = poly[k]
        qx, qy = poly[(k + 1) % m]
        sp = nx * px + ny * py - off
        sq = nx * qx + ny * qy - off
        if sp <= 0:
            out.append((px, py))
        if (sp <= 0) != (sq <= 0):
            f = sp / (sp - sq)
            out.append((px + (qx - px) * f, py + (qy - py) * f))
    return out


def cells(dt: Delaunay, box, neighbors=None, as_lists: bool = False):
    """Every site's Voronoi cell clipped to a region, counterclockwise. The region is a box (x0, y0, x1, y1) or a
    convex polygon given as a list of (x, y) corners in counterclockwise order. Duplicates get no cell."""
    xs, ys = dt.x, dt.y
    nbrs = dt.vertex_neighbors() if neighbors is None else neighbors
    if len(box) == 4 and np.ndim(box[0]) == 0:
        x0, y0, x1, y1 = box
        base = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    else:
        base = [(float(x), float(y)) for x, y in box]
    out = []
    for p in range(len(xs)):
        poly = [] if p in dt.duplicate_of else base
        px, py = xs[p], ys[p]
        for q in nbrs[p]:
            if not poly:
                break
            # |x − p| ≤ |x − q|  ⇔  2(q − p)·x ≤ |q|² − |p|²
            qx, qy = xs[q], ys[q]
            poly = _clip(poly, 2 * (qx - px), 2 * (qy - py), qx * qx + qy * qy - px * px - py * py)
        out.append(poly if as_lists else np.array(poly, dtype=float).reshape(-1, 2))
    return out


def colour(neighbors: list[list[int]], previous=None, palette: int = 7) -> list[int]:
    """Give each site a colour that no Delaunay neighbour has, keeping its previous colour where possible.

    The Delaunay graph is planar, so it always has a vertex of degree at most 5. Colouring in reverse
    smallest-last order, each vertex meets at most 5 coloured neighbours, so a palette of 7 always leaves a
    choice of at least two (the choice is spread over the free colours so the window doesn't look striped).
    With a previous colouring the order is by index instead, so most sites keep their colour while points move;
    then a site whose neighbours use the whole palette takes the least used colour among them.
    """
    n = len(neighbors)
    out = [-1] * n
    if previous is None:
        deg = [len(nb) for nb in neighbors]
        alive = set(range(n))
        order = []
        while alive:
            v = min(alive, key=lambda i: (deg[i], i))
            order.append(v)
            alive.remove(v)
            for u in neighbors[v]:
                if u in alive:
                    deg[u] -= 1
        order.reverse()
        previous = [-1] * n
    else:
        order = range(n)
    for v in order:
        used = [out[u] for u in neighbors[v] if out[u] >= 0]
        prev = previous[v] if v < len(previous) else -1
        if prev >= 0 and prev not in used:
            out[v] = prev
            continue
        free = [c for c in range(palette) if c not in used]
        out[v] = free[(v * 7) % len(free)] if free else min(range(palette), key=used.count)
    return out


def area_centroid_moment(poly, p):
    """Area, centroid and ∫|x − p|² over a polygon given as a list of (x, y), in plain Python (small polygons).
    The moment comes from fanning triangles out of p: for the triangle (0, a, b), ∫|x|² = A/6 (|a|² + |b|² + a·b)."""
    px, py = p
    area = cx = cy = moment = 0.0
    m = len(poly)
    for k in range(m):
        ax, ay = poly[k]
        bx, by = poly[(k + 1) % m]
        cross = ax * by - bx * ay
        area += cross
        cx += (ax + bx) * cross
        cy += (ay + by) * cross
        ux, uy, vx, vy = ax - px, ay - py, bx - px, by - py
        moment += (ux * vy - uy * vx) / 12 * (ux * ux + uy * uy + vx * vx + vy * vy + ux * vx + uy * vy)
    area /= 2
    if area == 0:
        return 0.0, (px, py), 0.0
    return area, (cx / (6 * area), cy / (6 * area)), moment


def polygon_area_centroid(poly: np.ndarray) -> tuple[float, np.ndarray]:
    if len(poly) < 3:
        return 0.0, poly.mean(axis=0) if len(poly) else np.zeros(2)
    x, y = poly[:, 0], poly[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x * yn - xn * y
    area = cross.sum() / 2
    if area == 0:
        return 0.0, poly.mean(axis=0)
    cx = ((x + xn) * cross).sum() / (6 * area)
    cy = ((y + yn) * cross).sum() / (6 * area)
    return float(area), np.array([cx, cy])


def nearest_site_image(points: np.ndarray, shape, box) -> np.ndarray:
    """Label each pixel centre of a grid covering `box` with its nearest site, by brute force in chunks.
    Used only to test the clipped cells."""
    h, w = shape
    x0, y0, x1, y1 = box
    xs = x0 + (np.arange(w) + 0.5) * (x1 - x0) / w
    ys = y0 + (np.arange(h) + 0.5) * (y1 - y0) / h
    X, Y = np.meshgrid(xs, ys)
    q = np.column_stack([X.ravel(), Y.ravel()])
    out = np.empty(len(q), dtype=np.int64)
    for s in range(0, len(q), 4096):
        d = ((q[s:s + 4096, None, :] - points[None, :, :]) ** 2).sum(-1)
        out[s:s + 4096] = d.argmin(1)
    return out.reshape(h, w)
