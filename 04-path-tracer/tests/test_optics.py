import numpy as np
import pytest

from tracer.camera import Camera
from tracer.render import _glass

rng = np.random.default_rng(9)


def refract_always(d, normal, ior):
    """Run _glass with a random stream that never chooses reflection (unless total internal reflection)."""

    class NoReflect:
        def random(self, n):
            return np.ones(n)

    return _glass(d, normal, np.full(len(d), ior), NoReflect())


def test_snell_law_on_entering_and_leaving():
    theta = np.radians(np.linspace(1, 80, 30))
    d = np.stack([np.sin(theta), -np.cos(theta), np.zeros_like(theta)], axis=1)
    n = np.tile([0.0, 1.0, 0.0], (len(d), 1))
    inside = refract_always(d, n, 1.5)
    sin_t = np.hypot(inside[:, 0], inside[:, 2])
    assert np.allclose(np.sin(theta), 1.5 * sin_t)
    assert np.all(inside[:, 1] < 0)  # still travelling down, into the glass
    # Out through the parallel bottom face (outward normal -y): the ray leaves parallel to how it came in.
    out = refract_always(inside, -n, 1.5)
    assert np.allclose(out, d)


def test_total_internal_reflection_past_the_critical_angle():
    theta = np.radians(50)  # critical angle for glass to air is 41.8 degrees
    d = np.array([[np.sin(theta), np.cos(theta), 0.0]])  # inside, heading up to the surface
    out = refract_always(d, np.array([[0.0, 1.0, 0.0]]), 1.5)
    assert np.allclose(out, [[np.sin(theta), -np.cos(theta), 0.0]])


def test_reflection_fraction_matches_fresnel():
    d = np.tile([0.0, -1.0, 0.0], (200_000, 1))
    out = _glass(d, np.tile([0.0, 1.0, 0.0], (len(d), 1)), np.full(len(d), 1.5), rng)
    assert np.mean(out[:, 1] > 0) == pytest.approx(0.04, abs=2e-3)


def test_thin_lens_rays_meet_on_the_plane_of_focus():
    cam = Camera(position=(0, 0, 0), look_at=(0, 0, 1), vfov=40, aperture=0.1, focus_distance=3.0)
    o, d = cam.rays(8, 6, np.random.default_rng(1), jitter=False)
    o2, d2 = cam.rays(8, 6, np.random.default_rng(2), jitter=False)
    assert not np.allclose(o, o2)  # different points on the lens
    hit = o + d * ((3.0 - o[:, 2]) / d[:, 2])[:, None]
    hit2 = o2 + d2 * ((3.0 - o2[:, 2]) / d2[:, 2])[:, None]
    assert np.allclose(hit, hit2)
    # Nearer than focus the same pixel's rays spread out.
    near = o + d * ((1.0 - o[:, 2]) / d[:, 2])[:, None]
    near2 = o2 + d2 * ((1.0 - o2[:, 2]) / d2[:, 2])[:, None]
    assert np.abs(near - near2).max() > 0.01


def test_pinhole_and_lens_agree_at_the_focus():
    pin = Camera(position=(0, 0, 0), look_at=(0, 0, 1), vfov=40)
    lens = Camera(position=(0, 0, 0), look_at=(0, 0, 1), vfov=40, aperture=0.05, focus_distance=2.0)
    o, d = pin.rays(5, 5, None, jitter=False)
    ol, dl = lens.rays(5, 5, np.random.default_rng(0), jitter=False)
    at = lambda o, d: o + d * ((2.0 - o[:, 2]) / d[:, 2])[:, None]
    assert np.allclose(at(o, d), at(ol, dl))
