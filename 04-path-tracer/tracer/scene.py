"""Scenes: triangles (through the BVH), spheres and planes, each with a material.

Materials:
- diffuse: Lambertian, f_r = albedo / pi. May also emit (then its triangles are lights).
- glass: a smooth dielectric with refractive index ior. Reflects or refracts by Snell's law
  and the Fresnel equations; albedo tints what passes through.
- mirror: perfect reflection, tinted by albedo.
Emission is one-sided, from the side the triangle's normal points to (counter-clockwise).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tracer.bvh import BVH, numba_available
from tracer.geometry import intersect_plane, intersect_spheres, intersect_triangles, triangle_normals
from tracer.sampling import TriangleLights

DIFFUSE, GLASS, MIRROR = 0, 1, 2
KINDS = {"diffuse": DIFFUSE, "glass": GLASS, "mirror": MIRROR}
BRUTE_LIMIT = 256


@dataclass
class Material:
    albedo: tuple = (0.8, 0.8, 0.8)
    emission: tuple = (0.0, 0.0, 0.0)
    kind: str = "diffuse"
    ior: float = 1.5


@dataclass
class Hit:
    t: np.ndarray  # inf where nothing was hit
    normal: np.ndarray  # geometric normal, not flipped toward the ray
    material: np.ndarray  # index into the scene's materials, -1 on a miss
    triangle: np.ndarray  # triangle index, -1 if the hit was a sphere, plane or miss

    @property
    def found(self):
        return np.isfinite(self.t)


@dataclass
class Scene:
    materials: dict = field(default_factory=dict)
    environment: tuple = (0.0, 0.0, 0.0)  # radiance arriving from every direction that escapes
    backend: str = "auto"  # "brute", "numpy" (BVH), "numba" (compiled BVH), or "auto"

    def __post_init__(self):
        self._names: list[str] = []
        self._tris: list[tuple] = []
        self._spheres: list[tuple] = []
        self._planes: list[tuple] = []
        self.built = False

    # Building

    def material(self, name: str) -> int:
        if name not in self._names:
            self._names.append(name)
        return self._names.index(name)

    def triangle(self, a, b, c, material: str):
        self._tris.append((a, b, c, self.material(material)))

    def quad(self, a, b, c, d, material: str):
        """Corners in order around the quad, counter-clockwise seen from the front."""
        self.triangle(a, b, c, material)
        self.triangle(a, c, d, material)

    def sphere(self, centre, radius, material: str):
        self._spheres.append((centre, radius, self.material(material)))

    def plane(self, normal, offset, material: str):
        self._planes.append((normal, offset, self.material(material)))

    def build(self) -> "Scene":
        mats = [self.materials[name] for name in self._names]
        self.albedo = np.array([m.albedo for m in mats], dtype=float).reshape(-1, 3)
        self.emission = np.array([m.emission for m in mats], dtype=float).reshape(-1, 3)
        self.kind = np.array([KINDS[m.kind] for m in mats], dtype=int)
        self.ior = np.array([m.ior for m in mats], dtype=float)
        t = self._tris
        self.v0 = np.array([x[0] for x in t], dtype=float).reshape(-1, 3)
        self.v1 = np.array([x[1] for x in t], dtype=float).reshape(-1, 3)
        self.v2 = np.array([x[2] for x in t], dtype=float).reshape(-1, 3)
        self.tri_material = np.array([x[3] for x in t], dtype=int)
        self.tri_normal = triangle_normals(self.v1 - self.v0, self.v2 - self.v0) if len(t) else np.zeros((0, 3))
        self.sphere_centre = np.array([s[0] for s in self._spheres], dtype=float).reshape(-1, 3)
        self.sphere_radius = np.array([s[1] for s in self._spheres], dtype=float)
        self.sphere_material = np.array([s[2] for s in self._spheres], dtype=int)
        if np.any(self.emission[self.sphere_material].max(axis=1, initial=0) > 0):
            raise ValueError("only triangles can emit: lights must be sampleable for next-event estimation")
        self.bvh = BVH(self.v0, self.v1, self.v2) if len(t) else None
        if self.backend == "auto":
            # Numba where it exists. Without it, testing every triangle in one NumPy call beats walking
            # a BVH node by node from Python until the scene has a few hundred triangles.
            self.backend = "numba" if numba_available() else "brute" if len(t) < BRUTE_LIMIT else "numpy"
        emits = np.flatnonzero(self.emission[self.tri_material].max(axis=1) > 0) if len(t) else np.array([], int)
        self.lights = TriangleLights(self.v0[emits], self.v1[emits], self.v2[emits],
                                     self.emission[self.tri_material[emits]], emits) if len(emits) else None
        self.light_of_triangle = np.full(len(t), -1)
        self.light_of_triangle[emits] = np.arange(len(emits))
        points = [self.v0, self.v1, self.v2, self.sphere_centre - self.sphere_radius[:, None],
                  self.sphere_centre + self.sphere_radius[:, None]]
        allp = np.concatenate([p for p in points if len(p)]) if any(len(p) for p in points) else np.zeros((1, 3))
        self.extent = float(np.ptp(allp, axis=0).max()) or 1.0
        self.offset = 1e-5 * self.extent  # how far a new ray starts off the surface it leaves
        self.built = True
        return self

    # Queries

    def intersect(self, o, d) -> Hit:
        n = len(o)
        t = np.full(n, np.inf)
        normal = np.zeros((n, 3))
        mat = np.full(n, -1)
        tri = np.full(n, -1)
        if self.bvh is not None:
            if self.backend == "brute":
                tt, k, _, _ = intersect_triangles(o, d, self.v0, self.v1 - self.v0, self.v2 - self.v0)
            else:
                tt, k, _, _ = self.bvh.intersect(o, d, backend=self.backend)
            hit = k >= 0
            t[hit] = tt[hit]
            tri[hit] = k[hit]
            normal[hit] = self.tri_normal[k[hit]]
            mat[hit] = self.tri_material[k[hit]]
        if len(self.sphere_radius):
            ts, ks = intersect_spheres(o, d, self.sphere_centre, self.sphere_radius)
            closer = ts < t
            t[closer] = ts[closer]
            p = o[closer] + ts[closer, None] * d[closer]
            normal[closer] = (p - self.sphere_centre[ks[closer]]) / self.sphere_radius[ks[closer], None]
            mat[closer] = self.sphere_material[ks[closer]]
            tri[closer] = -1
        for pn, off, m in self._planes:
            tp = intersect_plane(o, d, pn, off)
            closer = tp < t
            t[closer] = tp[closer]
            normal[closer] = np.asarray(pn, dtype=float) / np.linalg.norm(pn)
            mat[closer] = m
            tri[closer] = -1
        return Hit(t, normal, mat, tri)

    def occluded(self, o, d, tmax) -> np.ndarray:
        """Is anything between o and o + tmax d? For shadow rays."""
        blocked = np.zeros(len(o), dtype=bool)
        if self.bvh is not None:
            if self.backend == "brute":
                tt = intersect_triangles(o, d, self.v0, self.v1 - self.v0, self.v2 - self.v0, tmax)[0]
                blocked |= np.isfinite(tt)
            else:
                blocked |= self.bvh.occluded(o, d, tmax, backend=self.backend)
        if len(self.sphere_radius):
            blocked |= intersect_spheres(o, d, self.sphere_centre, self.sphere_radius)[0] < tmax
        for pn, off, _ in self._planes:
            blocked |= intersect_plane(o, d, pn, off) < tmax
        return blocked
