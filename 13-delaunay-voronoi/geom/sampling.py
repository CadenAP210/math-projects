"""Point sets in the unit square: white noise, jittered grid, Poisson-disk darts, and Lloyd relaxation.

Lloyd's method moves every site to the centroid of its Voronoi cell and repeats. Each step lowers the energy
Σ ∫_cell |x − site|² dx, and the fixed points are centroidal Voronoi tessellations: cells close to regular
hexagons, sites evenly spaced with no clumps and no large gaps. That is blue noise, with little power at low
frequencies. With a density ρ(x), the centroids are ρ-weighted and the sites crowd where ρ is large, which is
how stippled images are made.
"""

from __future__ import annotations

import numpy as np

from .delaunay import Delaunay
from .voronoi import area_centroid_moment, cells, polygon_area_centroid

UNIT = (0.0, 0.0, 1.0, 1.0)


def white(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.random((n, 2))


def jittered(n: int, rng: np.random.Generator) -> np.ndarray:
    k = int(round(np.sqrt(n)))
    g = (np.indices((k, k)).reshape(2, -1).T + rng.random((k * k, 2))) / k
    return g[:, ::-1]


def from_density(density: np.ndarray, n: int, rng: np.random.Generator, box=UNIT) -> np.ndarray:
    """n points drawn with probability proportional to the density (a pixel, then a uniform spot inside it).
    Weighted Lloyd needs this as its start: it only moves each site within its own neighbourhood, so from a
    uniform start the sites never migrate towards the dense regions in bulk."""
    h, w = density.shape
    prob = np.clip(density, 0, None).ravel()
    idx = rng.choice(h * w, size=n, p=prob / prob.sum())
    r, c = np.divmod(idx, w)
    x0, y0, x1, y1 = box
    return np.column_stack([x0 + (c + rng.random(n)) * (x1 - x0) / w, y0 + (r + rng.random(n)) * (y1 - y0) / h])


def poisson_disk(n: int, rng: np.random.Generator, attempts: int = 30) -> np.ndarray:
    """Bridson's algorithm with radius chosen so the square fills with about n points."""
    r = 0.75 * np.sqrt(2 / (np.sqrt(3) * n))  # a fraction of the hexagonal spacing for n points
    cell = r / np.sqrt(2)
    g = int(np.ceil(1 / cell))
    grid = -np.ones((g, g), dtype=np.int64)
    pts = [rng.random(2)]
    grid[int(pts[0][1] / cell), int(pts[0][0] / cell)] = 0
    active = [0]
    while active:
        k = rng.integers(len(active))
        base = pts[active[k]]
        for _ in range(attempts):
            ang = rng.random() * 2 * np.pi
            rad = r * (1 + rng.random())
            q = base + rad * np.array([np.cos(ang), np.sin(ang)])
            if not (0 <= q[0] < 1 and 0 <= q[1] < 1):
                continue
            gx, gy = int(q[0] / cell), int(q[1] / cell)
            near = grid[max(gy - 2, 0):gy + 3, max(gx - 2, 0):gx + 3]
            near = near[near >= 0]
            if len(near) and (((np.array(pts)[near] - q) ** 2).sum(1) < r * r).any():
                continue
            grid[gy, gx] = len(pts)
            active.append(len(pts))
            pts.append(q)
            break
        else:
            active.pop(k)
    return np.array(pts)


def _weighted_centroids(polys, density: np.ndarray, box):
    """ρ-weighted centroid of each convex cell, from the density's pixels (centres) inside it."""
    h, w = density.shape
    x0, y0, x1, y1 = box
    sx, sy = (x1 - x0) / w, (y1 - y0) / h
    out = []
    for poly in polys:
        if len(poly) < 3:
            out.append(None)
            continue
        c0 = max(int((poly[:, 0].min() - x0) / sx), 0)
        c1 = min(int(np.ceil((poly[:, 0].max() - x0) / sx)), w)
        r0 = max(int((poly[:, 1].min() - y0) / sy), 0)
        r1 = min(int(np.ceil((poly[:, 1].max() - y0) / sy)), h)
        xs = x0 + (np.arange(c0, c1) + 0.5) * sx
        ys = y0 + (np.arange(r0, r1) + 0.5) * sy
        X, Y = np.meshgrid(xs, ys)
        inside = np.ones(X.shape, dtype=bool)
        m = len(poly)
        for k in range(m):
            p, q = poly[k], poly[(k + 1) % m]
            inside &= (q[0] - p[0]) * (Y - p[1]) - (q[1] - p[1]) * (X - p[0]) >= 0
        wts = density[r0:r1, c0:c1] * inside
        tot = wts.sum()
        if tot <= 0:
            out.append(polygon_area_centroid(poly)[1])
        else:
            out.append(np.array([(wts * X).sum() / tot, (wts * Y).sum() / tot]))
    return out


def lloyd_step(points: np.ndarray, box=UNIT, density: np.ndarray | None = None):
    """One Lloyd iteration inside `box` (a box or a convex polygon, as `cells` takes). Returns the new points, the
    cells used, and the energy Σ ∫ |x − site|² over the (unweighted) cells before the move."""
    dt = Delaunay(points)
    new = np.asarray(points, dtype=float).copy()
    if density is None:
        polys = cells(dt, box, as_lists=True)
        energy = 0.0
        for i, poly in enumerate(polys):
            if len(poly) < 3:
                continue
            area, c, moment = area_centroid_moment(poly, (dt.x[i], dt.y[i]))
            if area > 0:
                new[i] = c
                energy += moment
        return new, polys, energy
    polys = cells(dt, box)
    for i, c in enumerate(_weighted_centroids(polys, density, box)):
        if c is not None:
            new[i] = c
    return new, polys, 0.0


def lloyd(points: np.ndarray, iterations: int, box=UNIT, density=None, record: bool = False):
    pts = np.asarray(points, dtype=float).copy()
    energies = []
    for _ in range(iterations):
        pts, _, e = lloyd_step(pts, box, density)
        energies.append(e)
    return (pts, energies) if record else pts


# ----------------------------------------------------------------------------------------------- measures


def min_distance(points: np.ndarray) -> float:
    """Smallest distance between two points, via Delaunay edges (the closest pair is always one)."""
    dt = Delaunay(points)
    e = dt.edges()
    return float(np.sqrt(((points[e[:, 0]] - points[e[:, 1]]) ** 2).sum(1)).min())


def normalized_min_distance(points: np.ndarray) -> float:
    """Minimum distance as a fraction of the hexagonal-packing spacing for this many points in a unit area.
    White noise gives values near 0, good blue noise around 0.75 to 0.9 (Lagae and Dutré)."""
    n = len(points)
    return min_distance(points) / np.sqrt(2 / (np.sqrt(3) * n))


def radial_spectrum(points: np.ndarray, kmax: int = 48):
    """Radially averaged periodogram |Σ exp(−2πi k·x)|² / n over integer frequencies k, |k| ≤ kmax.
    Flat (≈ 1) for white noise; near 0 at low frequency for blue noise."""
    n = len(points)
    ks = np.arange(-kmax, kmax + 1)
    KX, KY = np.meshgrid(ks, ks)
    ph = np.exp(-2j * np.pi * np.outer(points[:, 0], ks))
    qh = np.exp(-2j * np.pi * np.outer(points[:, 1], ks))
    P = np.abs(qh.T @ ph) ** 2 / n  # [ky, kx]
    r = np.hypot(KX, KY)
    radii = np.arange(1, kmax + 1)
    prof = np.array([P[(r >= k - 0.5) & (r < k + 0.5)].mean() for k in radii])
    return radii, prof
