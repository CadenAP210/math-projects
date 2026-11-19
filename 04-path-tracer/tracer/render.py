"""Steps 2 to 4: a path tracer estimating the rendering equation

    L_o(x, w_o) = L_e(x, w_o) + integral over the hemisphere of f_r(x, w_i, w_o) L_i(x, w_i) cos(theta_i) dw_i

by following one random path per pixel sample. At each bounce the path's throughput
(the product of f_r cos / pdf so far) multiplies whatever light the path meets.

It is written "wavefront" style: all paths advance one bounce at a time as NumPy arrays,
dropping paths as they end. The same code runs on the desktop and in the browser.

Russian roulette ends paths without bias. From the third bounce, continue with
probability q (here the throughput's largest channel, at most 0.95) and divide by q:
E[estimate] = q * (X / q) + (1 - q) * 0 = X. Long paths cost less; the mean is unchanged;
the variance goes up a little.

Next-event estimation: at each diffuse bounce, also sample a point on a light directly
and test it with a shadow ray. With MIS, a path that reaches a light through the BRDF
sample is weighted by the power heuristic against the light-sampling pdf of the same
direction, and the explicit light sample against the BRDF pdf, so each path is counted
once in total.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tracer.sampling import cosine_hemisphere, fresnel_dielectric, power_heuristic, to_world, uniform_hemisphere
from tracer.scene import DIFFUSE, GLASS, MIRROR, Scene

RR_START = 3
RR_MAX = 0.95


@dataclass
class Options:
    sampling: str = "cosine"  # BRDF sampling: "uniform" or "cosine"
    nee: bool = True  # next-event estimation: sample lights directly
    mis: bool = True  # combine light and BRDF samples with the power heuristic (needs nee)
    roulette: bool = True
    max_depth: int = 1000  # with roulette this is a safety net, almost never reached


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def trace(scene: Scene, o, d, rng, opts: Options = Options()):
    """Radiance along each ray: one sample of the path-traced estimate per ray."""
    n = len(o)
    radiance = np.zeros((n, 3))
    throughput = np.ones((n, 3))
    path = np.arange(n)  # which output each live path writes to
    prev_pdf = np.zeros(n)  # solid-angle pdf of the BRDF sample that led here, for MIS
    specular = np.ones(n, dtype=bool)  # camera rays and mirror/glass bounces count emission fully
    env = np.asarray(scene.environment, dtype=float)
    lights = scene.lights
    use_nee = opts.nee and lights is not None
    for depth in range(opts.max_depth):
        if len(path) == 0:
            break
        hit = scene.intersect(o, d)
        found = hit.found
        if env.any():
            miss = ~found
            radiance[path[miss]] += throughput[miss] * env

        # Emission, one-sided.
        mat = hit.material
        emit = np.zeros((len(path), 3))
        front = _dot(hit.normal, d) < 0
        lit = found & front
        emit[lit] = scene.emission[mat[lit]]
        glowing = emit.max(axis=1) > 0
        if glowing.any():
            weight = np.ones(len(path))
            if use_nee:
                # Diffuse bounces already gathered this light by next-event estimation.
                later = glowing & ~specular
                if opts.mis:
                    cos_l = -_dot(hit.normal[later], d[later])
                    pdf_light = hit.t[later] ** 2 / (cos_l * lights.total_area)
                    weight[later] = power_heuristic(prev_pdf[later], pdf_light)
                else:
                    weight[later] = 0.0
            radiance[path[glowing]] += throughput[glowing] * emit[glowing] * weight[glowing, None]

        # Keep the paths that hit something.
        keep = np.flatnonzero(found)
        path, throughput, o, d = path[keep], throughput[keep], o[keep], d[keep]
        t, normal, mat = hit.t[keep], hit.normal[keep], mat[keep]
        x = o + t[:, None] * d
        kind = scene.kind[mat]
        albedo = scene.albedo[mat]
        new_d = np.empty_like(d)
        new_pdf = np.zeros(len(path))
        new_specular = np.zeros(len(path), dtype=bool)
        # The normal on the side the ray arrived from.
        facing = np.where((_dot(normal, d) < 0)[:, None], normal, -normal)

        diffuse = np.flatnonzero(kind == DIFFUSE)
        if len(diffuse):
            xd, nd = x[diffuse], facing[diffuse]
            if use_nee:
                radiance_nee = _next_event(scene, xd, nd, albedo[diffuse], rng, opts)
                radiance[path[diffuse]] += throughput[diffuse] * radiance_nee
            u1, u2 = rng.random(len(diffuse)), rng.random(len(diffuse))
            if opts.sampling == "uniform":
                local, pdf = uniform_hemisphere(u1, u2)
                throughput[diffuse] *= albedo[diffuse] * (local[:, 2] / np.pi / pdf)[:, None]
            else:
                local, pdf = cosine_hemisphere(u1, u2)
                throughput[diffuse] *= albedo[diffuse]  # f_r cos / pdf = (albedo / pi) cos / (cos / pi)
            new_d[diffuse] = to_world(local, nd)
            new_pdf[diffuse] = pdf

        mirror = np.flatnonzero(kind == MIRROR)
        if len(mirror):
            nm = facing[mirror]
            dm = d[mirror]
            new_d[mirror] = dm - 2 * _dot(dm, nm)[:, None] * nm
            throughput[mirror] *= albedo[mirror]
            new_specular[mirror] = True

        glass = np.flatnonzero(kind == GLASS)
        if len(glass):
            new_d[glass] = _glass(d[glass], normal[glass], scene.ior[mat[glass]], rng)
            throughput[glass] *= albedo[glass]
            new_specular[glass] = True

        # Start the next ray just off the surface, on the side it leaves toward.
        side = np.where((_dot(new_d, normal) > 0)[:, None], normal, -normal)
        o = x + scene.offset * side
        d = new_d
        prev_pdf = new_pdf
        specular = new_specular

        if opts.roulette and depth + 1 >= RR_START:
            q = np.minimum(throughput.max(axis=1), RR_MAX)
            live = rng.random(len(path)) < q
            throughput = throughput / np.where(q > 0, q, 1.0)[:, None]
        else:
            live = throughput.max(axis=1) > 0
        path, throughput, o, d = path[live], throughput[live], o[live], d[live]
        prev_pdf, specular = prev_pdf[live], specular[live]
    return radiance


def _next_event(scene: Scene, x, n, albedo, rng, opts: Options):
    """Direct light at diffuse points x (normals n facing the incoming ray): one light sample each."""
    lights = scene.lights
    m = len(x)
    points, ln, k, pdf_area = lights.sample(rng.random(m), rng.random(m), rng.random(m))
    to = points - x
    dist2 = _dot(to, to)
    dist = np.sqrt(dist2)
    wi = to / dist[:, None]
    cos_x = _dot(n, wi)
    cos_l = -_dot(ln, wi)
    ok = (cos_x > 0) & (cos_l > 0)
    out = np.zeros((m, 3))
    if not ok.any():
        return out
    idx = np.flatnonzero(ok)
    # The shadow ray runs from just off the surface to just short of the light, so neither end can block it.
    start = x[idx] + scene.offset * n[idx]
    span = points[idx] - start
    reach = np.sqrt(_dot(span, span))
    blocked = scene.occluded(start, span / reach[:, None], reach - scene.offset)
    idx = idx[~blocked]
    pdf_light = pdf_area[idx] * dist2[idx] / cos_l[idx]  # area pdf to solid angle
    f = albedo[idx] / np.pi
    contrib = f * lights.emission[k[idx]] * (cos_x[idx] / pdf_light)[:, None]
    if opts.mis:
        pdf_bsdf = cos_x[idx] / np.pi if opts.sampling == "cosine" else np.full(len(idx), 1 / (2 * np.pi))
        contrib *= power_heuristic(pdf_light, pdf_bsdf)[:, None]
    out[idx] = contrib
    return out


def _glass(d, normal, ior, rng):
    """Reflect with probability F (Fresnel), otherwise refract by Snell's law.

    Choosing by F and not weighting makes this an exact sample of the delta BSDF: the
    reflected and transmitted parts of the light carry F and 1 - F of it, and nothing is lost.
    """
    cos_i = -_dot(d, normal)
    entering = cos_i > 0
    eta = np.where(entering, ior, 1 / ior)  # n_transmitted / n_incident
    n = np.where(entering[:, None], normal, -normal)  # against the incoming ray
    cos_i = np.abs(cos_i)
    f = fresnel_dielectric(cos_i, eta)
    sin_t2 = (1 - cos_i**2) / eta**2
    reflect = (rng.random(len(d)) < f) | (sin_t2 >= 1)  # past the critical angle there is no refracted ray
    cos_t = np.sqrt(np.maximum(0.0, 1 - sin_t2))
    refracted = d / eta[:, None] + (cos_i / eta - cos_t)[:, None] * n
    reflected = d + 2 * cos_i[:, None] * n
    out = np.where(reflect[:, None], reflected, refracted)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


@dataclass
class Accumulator:
    """Running per-pixel sums, for the mean and the sample variance of the estimate."""

    width: int
    height: int

    def __post_init__(self):
        self.sum = np.zeros((self.height * self.width, 3))
        self.sum_sq = np.zeros((self.height * self.width, 3))
        self.samples = 0

    def add(self, radiance):
        self.sum += radiance
        self.sum_sq += radiance * radiance
        self.samples += 1

    def mean(self):
        return (self.sum / max(self.samples, 1)).reshape(self.height, self.width, 3)

    def variance(self):
        """Per-pixel variance of a single sample (divide by N for the variance of the mean)."""
        n = max(self.samples, 2)
        m = self.sum / n
        return (np.maximum(self.sum_sq / n - m * m, 0) * n / (n - 1)).reshape(self.height, self.width, 3)


def render(scene: Scene, camera, width, height, spp, rng, opts: Options = Options(), acc=None):
    if not scene.built:
        scene.build()
    acc = acc or Accumulator(width, height)
    for _ in range(spp):
        o, d = camera.rays(width, height, rng)
        acc.add(trace(scene, o, d, rng, opts))
    return acc
