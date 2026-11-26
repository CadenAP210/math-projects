"""Terrain meshes from an elevation grid by greedy insertion (Garland and Heckbert, 1995).

Start from the four corners. Repeatedly find the grid sample farthest (vertically) from the current
triangulated surface and insert it into the Delaunay triangulation. Only the triangles created by an insertion
need their worst sample recomputed, and a heap keeps the global worst on top. The result puts vertices where the
ground bends, ridges and the crater rim, and few on smooth slopes.
"""

from __future__ import annotations

import heapq
from pathlib import Path

import numpy as np

from .delaunay import GHOST, Delaunay

ROOT = Path(__file__).resolve().parent.parent


def load_terrain():
    with np.load(ROOT / "data" / "terrain.npz") as d:
        return d["elevation"].astype(float), float(d["metres_per_pixel"])


def _triangle_pixels(x, y, tri):
    """Grid samples (integer coordinates) inside or on a triangle, and their barycentric weights."""
    (ax, ay), (bx, by), (cx, cy) = (x[tri[0]], y[tri[0]]), (x[tri[1]], y[tri[1]]), (x[tri[2]], y[tri[2]])
    c0, c1 = int(np.ceil(min(ax, bx, cx))), int(np.floor(max(ax, bx, cx)))
    r0, r1 = int(np.ceil(min(ay, by, cy))), int(np.floor(max(ay, by, cy)))
    X, Y = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
    det = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    l1 = ((X - ax) * (cy - ay) - (Y - ay) * (cx - ax)) / det
    l2 = ((bx - ax) * (Y - ay) - (by - ay) * (X - ax)) / det
    l0 = 1 - l1 - l2
    tol = -1e-12
    inside = (l0 >= tol) & (l1 >= tol) & (l2 >= tol)
    return X[inside], Y[inside], l0[inside], l1[inside], l2[inside]


class GreedyMesh:
    def __init__(self, elevation: np.ndarray):
        self.z = np.asarray(elevation, dtype=float)
        h, w = self.z.shape
        self.dt = Delaunay()
        self.heap: list = []
        self.taken = np.zeros_like(self.z, dtype=bool)
        # Errors below this are rounding in the interpolation, not misfit.
        self.tol = 1e-9 * (float(np.abs(self.z).max()) + 1.0)
        for c, r in ((0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)):
            self._add(c, r)
        self._score(self.dt.real_triangles())

    def _add(self, c: int, r: int):
        self.taken[r, c] = True
        self.dt.insert(float(c), float(r))
        return self.dt.created

    def _score(self, ts):
        dt, z = self.dt, self.z
        for t in ts:
            v = dt.tv[t]
            if v is None or v[2] == GHOST:
                continue
            X, Y, l0, l1, l2 = _triangle_pixels(dt.x, dt.y, v)
            if len(X) == 0:
                continue
            za, zb, zc = (z[int(dt.y[i]), int(dt.x[i])] for i in v)
            err = np.abs(z[Y, X] - (l0 * za + l1 * zb + l2 * zc))
            k = int(err.argmax())
            if err[k] > self.tol and not self.taken[Y[k], X[k]]:
                heapq.heappush(self.heap, (-float(err[k]), t, tuple(v), int(X[k]), int(Y[k])))

    @property
    def vertices(self) -> int:
        return len(self.dt.x)

    def max_error(self) -> float:
        self._clean()
        return -self.heap[0][0] if self.heap else 0.0

    def _clean(self):
        dt = self.dt
        while self.heap:
            _, t, v, c, r = self.heap[0]
            if dt.tv[t] is not None and tuple(dt.tv[t]) == v and not self.taken[r, c]:
                return
            heapq.heappop(self.heap)

    def step(self) -> bool:
        """Insert the worst sample. False when the surface already fits every sample exactly."""
        self._clean()
        if not self.heap:
            return False
        _, _, _, c, r = heapq.heappop(self.heap)
        self._score(self._add(c, r))
        return True

    def run(self, vertices: int):
        while self.vertices < vertices and self.step():
            pass
        return self

    def surface(self) -> np.ndarray:
        """The triangulated surface sampled on the full grid."""
        dt, z = self.dt, self.z
        out = np.full(z.shape, np.nan)
        for t in dt.real_triangles():
            v = dt.tv[t]
            X, Y, l0, l1, l2 = _triangle_pixels(dt.x, dt.y, v)
            za, zb, zc = (z[int(dt.y[i]), int(dt.x[i])] for i in v)
            out[Y, X] = l0 * za + l1 * zb + l2 * zc
        return out

    def rms_error(self) -> float:
        return float(np.sqrt(np.mean((self.surface() - self.z) ** 2)))


def grid_mesh(elevation: np.ndarray, vertices: int):
    """A regular k × k grid of samples, triangulated: the baseline with about the same number of vertices."""
    h, w = elevation.shape
    k = max(2, int(round(np.sqrt(vertices))))
    cs = np.unique(np.round(np.linspace(0, w - 1, k)).astype(int))
    rs = np.unique(np.round(np.linspace(0, h - 1, k)).astype(int))
    pts = np.array([(c, r) for r in rs for c in cs], dtype=float)
    dt = Delaunay(pts)
    m = GreedyMesh.__new__(GreedyMesh)
    m.z = np.asarray(elevation, dtype=float)
    m.dt = dt
    return m


def hillshade(elevation: np.ndarray, metres: float, azimuth: float = 315.0, altitude: float = 45.0) -> np.ndarray:
    """Lambertian shading under a sun at the given azimuth (degrees clockwise from north) and altitude, in [0, 1].
    Rows run north to south, as in the tiles."""
    dzdy, dzdx = np.gradient(elevation, metres)
    nx, ny, nz = -dzdx, dzdy, np.ones_like(elevation)  # y flipped: row index grows southward
    norm = np.sqrt(nx**2 + ny**2 + nz**2)
    az, alt = np.radians(azimuth), np.radians(altitude)
    sx, sy, sz = np.sin(az) * np.cos(alt), np.cos(az) * np.cos(alt), np.sin(alt)
    return np.clip((nx * sx + ny * sy + nz * sz) / norm, 0, 1)
