"""A camera that makes one ray per pixel per call, jittered within the pixel.

Pinhole by default. With an aperture it is a thin lens (the stretch goal's depth of field):
each ray starts at a random point on the lens disc and aims at the point its pinhole ray
would reach on the plane of focus. Points on that plane are sharp, since every lens sample
for them converges there; everything nearer or further spreads into a disc of confusion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    position: tuple
    look_at: tuple
    up: tuple = (0.0, 1.0, 0.0)
    vfov: float = 40.0  # degrees, top to bottom
    aperture: float = 0.0  # lens radius; 0 is a pinhole
    focus_distance: float | None = None  # along the view axis; default: the look_at point

    def frame(self):
        p = np.asarray(self.position, dtype=float)
        forward = np.asarray(self.look_at, dtype=float) - p
        dist = float(np.linalg.norm(forward))
        forward /= dist
        right = np.cross(forward, self.up)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        return p, forward, right, up, dist

    def rays(self, width: int, height: int, rng, jitter: bool = True):
        """One ray per pixel, row-major from the top-left. Returns origins and unit directions."""
        p, forward, right, up, dist = self.frame()
        focus = self.focus_distance or dist
        half_h = np.tan(np.radians(self.vfov) / 2)
        half_w = half_h * width / height
        j, i = np.meshgrid(np.arange(width), np.arange(height))
        du, dv = (rng.random((2, height, width)) if jitter else np.full((2, height, width), 0.5))
        x = ((j + du) / width * 2 - 1) * half_w
        y = (1 - (i + dv) / height * 2) * half_h
        d = forward + x.reshape(-1, 1) * right + y.reshape(-1, 1) * up
        n = width * height
        if self.aperture <= 0:
            o = np.broadcast_to(p, (n, 3)).copy()
            return o, d / np.linalg.norm(d, axis=1, keepdims=True)
        target = p + d * focus  # d has unit length along the view axis, so this lies on the focal plane
        r = self.aperture * np.sqrt(rng.random(n))
        phi = 2 * np.pi * rng.random(n)
        o = p + (r * np.cos(phi))[:, None] * right + (r * np.sin(phi))[:, None] * up
        d = target - o
        return o, d / np.linalg.norm(d, axis=1, keepdims=True)
