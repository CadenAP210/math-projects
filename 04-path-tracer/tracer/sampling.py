"""Steps 3 and 4: where to send rays, and how much each one counts.

A Monte Carlo estimate of the integral of f is f(X) / p(X) for X drawn from density p.
It is unbiased for any p that is positive wherever f is, and its variance shrinks the
more p resembles f. For the rendering equation's integrand f_r L_i cos(theta):

- uniform hemisphere: p = 1 / (2 pi). Ignores everything.
- cosine-weighted: p = cos(theta) / pi. Cancels the cosine exactly; for a diffuse surface,
  f_r cos / p = albedo, a constant.
- light sampling: pick a point on a light by area (p_A = 1 / total area) and convert to
  solid angle, p_omega = p_A * d^2 / cos(theta_light). Finds small bright lights that
  hemisphere sampling almost never hits.

Multiple importance sampling takes both a light sample and a BRDF sample and weights
each by the power heuristic w_a = p_a^2 / (p_a^2 + p_b^2), so whichever strategy is good
for a given path dominates it, and the weights of the two estimates of any path sum to one.
"""

from __future__ import annotations

import numpy as np


def basis(n):
    """Two tangents t, b with (t, b, n) right-handed and orthonormal, without branches on n.

    Duff et al., "Building an Orthonormal Basis, Revisited" (2017).
    """
    sign = np.where(n[:, 2] >= 0, 1.0, -1.0)
    a = -1.0 / (sign + n[:, 2])
    b = n[:, 0] * n[:, 1] * a
    t = np.stack([1 + sign * n[:, 0] ** 2 * a, sign * b, -sign * n[:, 0]], axis=1)
    bb = np.stack([b, sign + n[:, 1] ** 2 * a, -n[:, 1]], axis=1)
    return t, bb


def to_world(local, n):
    t, b = basis(n)
    return local[:, :1] * t + local[:, 1:2] * b + local[:, 2:] * n


def uniform_hemisphere(u1, u2):
    """Directions about +z with pdf 1 / (2 pi): z is uniform on [0, 1] (Archimedes' hat-box theorem)."""
    z = u1
    r = np.sqrt(np.maximum(0.0, 1 - z * z))
    phi = 2 * np.pi * u2
    local = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)
    return local, np.full(len(u1), 1 / (2 * np.pi))


def cosine_hemisphere(u1, u2):
    """Directions about +z with pdf cos(theta) / pi: uniform on the unit disc, lifted onto the hemisphere (Malley)."""
    r = np.sqrt(u1)
    phi = 2 * np.pi * u2
    z = np.sqrt(np.maximum(0.0, 1 - u1))
    local = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)
    return local, z / np.pi


def power_heuristic(pa, pb):
    a2, b2 = pa * pa, pb * pb
    with np.errstate(invalid="ignore", divide="ignore"):
        w = a2 / (a2 + b2)
    return np.where(a2 + b2 > 0, w, 0.0)


def fresnel_dielectric(cos_i, eta):
    """Unpolarised Fresnel reflectance, exact. eta = n_transmitted / n_incident; cos_i > 0.

    Snell: sin_t = sin_i / eta. Past the critical angle (sin_t > 1) everything reflects.
    """
    cos_i = np.clip(cos_i, 0.0, 1.0)
    eta = np.broadcast_to(eta, cos_i.shape)
    sin_t2 = (1 - cos_i**2) / eta**2
    tir = sin_t2 >= 1
    cos_t = np.sqrt(np.maximum(0.0, 1 - sin_t2))
    rs = (cos_i - eta * cos_t) / (cos_i + eta * cos_t)
    rp = (eta * cos_i - cos_t) / (eta * cos_i + cos_t)
    return np.where(tir, 1.0, 0.5 * (rs * rs + rp * rp))


class TriangleLights:
    """The emitting triangles of a scene, sampled in proportion to area."""

    def __init__(self, v0, v1, v2, emission, ids):
        self.v0 = np.asarray(v0, dtype=float)
        self.e1 = np.asarray(v1, dtype=float) - self.v0
        self.e2 = np.asarray(v2, dtype=float) - self.v0
        cross = np.cross(self.e1, self.e2)
        self.area = 0.5 * np.linalg.norm(cross, axis=1)
        self.normal = cross / (2 * self.area[:, None])
        self.emission = np.asarray(emission, dtype=float)
        self.ids = np.asarray(ids)  # each light's index among the scene's triangles
        self.total_area = float(self.area.sum())
        self.cdf = np.cumsum(self.area) / self.total_area

    def __len__(self):
        return len(self.v0)

    def sample(self, u0, u1, u2):
        """Points uniform over the total light area: (points, normals, light index, pdf per unit area).

        Within a triangle, (1 - sqrt(u1), sqrt(u1) (1 - u2), sqrt(u1) u2) are uniform barycentrics.
        """
        k = np.minimum(np.searchsorted(self.cdf, u0, side="right"), len(self.cdf) - 1)
        s = np.sqrt(u1)
        b1, b2 = s * (1 - u2), s * u2
        points = self.v0[k] + b1[:, None] * self.e1[k] + b2[:, None] * self.e2[k]
        return points, self.normal[k], k, np.full(len(u0), 1.0 / self.total_area)
