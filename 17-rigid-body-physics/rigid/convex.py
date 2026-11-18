"""Stretch goal: arbitrary convex polyhedra, given only their vertices.

The hull is found by brute force, which is fine for the few dozen vertices of a game shape:
a plane through three points is a face plane exactly when every point lies on one side of
it. Mass properties come from splitting the solid into tetrahedra, one per triangle of
each face fanned to an interior point. A tetrahedron with vertices 0, a, b, c and volume V
has second moment

    integral of x x^T dV = V/20 (a a^T + b b^T + c c^T + s s^T),    s = a + b + c

and the inertia tensor is tr(C) 1 - C. Vertices are re-centred on the centre of mass, so
a body's position is its centre of mass, as for every other shape.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np


class Convex:
    def __init__(self, points, name: str = "convex"):
        p = np.asarray(points, dtype=float)
        scale = float(np.ptp(p, axis=0).max())
        eps = 1e-9 * max(scale, 1.0)
        planes = []
        for i, j, k in combinations(range(len(p)), 3):
            n = np.cross(p[j] - p[i], p[k] - p[i])
            size = np.linalg.norm(n)
            if size < eps * scale:
                continue  # collinear
            n /= size
            side = (p - p[i]) @ n
            if side.max() <= 1e3 * eps:
                planes.append((n, float(n @ p[i])))
            elif side.min() >= -1e3 * eps:
                planes.append((-n, float(-n @ p[i])))
        unique: list[tuple[np.ndarray, float]] = []
        for n, d in planes:
            if not any(np.allclose(n, m, atol=1e-7) and abs(d - e) < 1e3 * eps for m, e in unique):
                unique.append((n, d))

        faces_points = []
        for n, d in unique:
            on = [idx for idx in range(len(p)) if abs(p[idx] @ n - d) <= 1e3 * eps]
            faces_points.append((n, self._ordered(p, on, n)))
        used = sorted({idx for _, face in faces_points for idx in face})
        remap = {old: new for new, old in enumerate(used)}
        verts = p[used]
        faces = [[remap[i] for i in face] for _, face in faces_points]

        volume, centroid = self._volume_centroid(verts, faces)
        self.offset = centroid  # where the centre of mass was in the input coordinates
        self.vertices = verts - centroid
        self.faces = faces
        self.normals = np.array([n for n, _ in faces_points])
        self.volume = volume
        self.name = name
        self._second_moment = self._moment(self.vertices, faces)
        self.radius = float(np.linalg.norm(self.vertices, axis=1).max())

    @staticmethod
    def _ordered(p, indices, n):
        """Face vertices in counter-clockwise order seen from outside (normal toward the viewer)."""
        pts = p[indices]
        c = pts.mean(axis=0)
        u = pts[0] - c
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        angles = np.arctan2((pts - c) @ v, (pts - c) @ u)
        return [indices[i] for i in np.argsort(angles)]

    @staticmethod
    def _tetrahedra(verts, faces, ref):
        for face in faces:
            a = verts[face[0]] - ref
            for k in range(1, len(face) - 1):
                b = verts[face[k]] - ref
                c = verts[face[k + 1]] - ref
                yield a, b, c, float(np.dot(a, np.cross(b, c))) / 6.0

    def _volume_centroid(self, verts, faces):
        ref = verts.mean(axis=0)  # inside the hull, so every tetrahedron has positive volume
        volume = 0.0
        moment = np.zeros(3)
        for a, b, c, vol in self._tetrahedra(verts, faces, ref):
            volume += vol
            moment += vol * (a + b + c) / 4.0
        return volume, ref + moment / volume

    def _moment(self, verts, faces):
        c = np.zeros((3, 3))
        for a, b, cc, vol in self._tetrahedra(verts, faces, np.zeros(3)):
            s = a + b + cc
            c += vol / 20.0 * (np.outer(a, a) + np.outer(b, b) + np.outer(cc, cc) + np.outer(s, s))
        return c

    def inertia(self, mass: float) -> np.ndarray:
        c = self._second_moment * (mass / self.volume)
        return np.trace(c) * np.eye(3) - c

    def rest_on_face(self, index: int = 0) -> np.ndarray:
        """An orientation that turns the given face to point straight down."""
        return _between(self.normals[index], np.array([0.0, -1.0, 0.0]))


def _between(u, v) -> np.ndarray:
    """The shortest rotation taking unit vector u to unit vector v, as a quaternion."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    w = np.cross(u, v)
    c = float(u @ v)
    if c < -1 + 1e-12:  # opposite: turn half a revolution about any perpendicular axis
        axis = np.cross(u, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(u, [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        return np.array([0.0, *axis])
    q = np.array([1.0 + c, *w])
    return q / np.linalg.norm(q)


def tetrahedron(radius: float) -> Convex:
    s = radius / np.sqrt(3)
    return Convex([(s, s, s), (s, -s, -s), (-s, s, -s), (-s, -s, s)], name="tetrahedron")


def octahedron(radius: float) -> Convex:
    r = radius
    return Convex([(r, 0, 0), (-r, 0, 0), (0, r, 0), (0, -r, 0), (0, 0, r), (0, 0, -r)], name="octahedron")


def icosahedron(radius: float) -> Convex:
    phi = (1 + np.sqrt(5)) / 2
    s = radius / np.sqrt(1 + phi * phi)
    pts = []
    for a in (-1, 1):
        for b in (-1, 1):
            pts += [(0, a * s, b * phi * s), (a * s, b * phi * s, 0), (b * phi * s, 0, a * s)]
    return Convex(pts, name="icosahedron")


def prism(sides: int, radius: float, height: float) -> Convex:
    """A regular polygon of `sides` in the xz plane, extruded along y."""
    angles = 2 * np.pi * np.arange(sides) / sides
    ring = [(radius * np.cos(t), radius * np.sin(t)) for t in angles]
    return Convex([(x, y, z) for x, z in ring for y in (-height / 2, height / 2)], name=f"prism{sides}")
