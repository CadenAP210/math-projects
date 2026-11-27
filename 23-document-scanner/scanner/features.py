"""Corner features and matching, for stitching photos with a homography.

Harris corners, thinned so they spread over the image, each described by a small rotation-normalised patch
(Brown, Szeliski and Winder's MOPS descriptor, 2005), and matched with Lowe's ratio test.
"""

from __future__ import annotations

import math

import numpy as np

from . import filters as F
from .warp import bilinear


def harris(gray: np.ndarray, sigma_d: float = 1.0, sigma_i: float = 1.5, k: float = 0.05) -> np.ndarray:
    """Harris corner strength det(M) - k trace(M)^2, where M is the Gaussian-weighted sum of the gradient
    outer products [[Ix^2, Ix Iy], [Ix Iy, Iy^2]] around each pixel.

    M's eigenvalues measure how fast the image changes as a small window slides in each direction: both small
    on flat ground, one large along an edge, both large at a corner. det = l1 l2 and trace = l1 + l2, so the
    response is large only when both are.
    """
    gx, gy = F.sobel(F.gaussian_blur(gray, sigma_d))
    gx, gy = gx / 8.0, gy / 8.0  # the 3x3 Sobel kernel is 8 x the derivative
    sxx = F.gaussian_blur(gx * gx, sigma_i)
    syy = F.gaussian_blur(gy * gy, sigma_i)
    sxy = F.gaussian_blur(gx * gy, sigma_i)
    return sxx * syy - sxy * sxy - k * (sxx + syy) ** 2


def local_maxima(r: np.ndarray, radius: int = 2, border: int = 20) -> tuple[np.ndarray, np.ndarray]:
    from numpy.lib.stride_tricks import sliding_window_view

    size = 2 * radius + 1
    p = np.pad(r, radius, mode="constant", constant_values=-np.inf)
    mx = sliding_window_view(p, (size, size)).max((-1, -2))
    peak = (r == mx) & (r > 0)
    peak[:border] = peak[-border:] = False
    peak[:, :border] = peak[:, -border:] = False
    ys, xs = np.nonzero(peak)
    return np.c_[xs, ys].astype(float), r[ys, xs]


def anms(pts: np.ndarray, strength: np.ndarray, count: int = 500, robust: float = 0.9) -> np.ndarray:
    """Adaptive non-maximal suppression: keep the points that are strongest within the largest radius.

    Each point's suppression radius is the distance to the nearest point that is clearly stronger
    (strength * robust > its own). Taking the `count` largest radii spreads features evenly instead of piling
    them all on the most textured patch.
    """
    order = np.argsort(-strength)
    pts, strength = pts[order][:3000], strength[order][:3000]
    n = len(pts)
    radius = np.full(n, np.inf)
    for i in range(1, n):
        stronger = strength[:i] * robust > strength[i]
        if stronger.any():
            d = ((pts[:i][stronger] - pts[i]) ** 2).sum(1)
            radius[i] = d.min()
    keep = np.argsort(-radius)[:count]
    return pts[keep]


def orientations(gray: np.ndarray, pts: np.ndarray, sigma: float = 4.5) -> np.ndarray:
    gx, gy = F.sobel(F.gaussian_blur(gray, sigma))
    xi, yi = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
    return np.arctan2(gy[yi, xi], gx[yi, xi])


def describe(gray: np.ndarray, pts: np.ndarray, angles: np.ndarray, window: float = 40.0, n: int = 8) -> np.ndarray:
    """MOPS descriptor: an n x n grid of samples spaced window/n pixels apart, turned to the point's dominant
    gradient direction, from a copy blurred enough not to alias at that spacing. Each patch is then shifted
    and scaled to zero mean and unit variance, so a change in brightness or contrast doesn't change it."""
    spacing = window / n
    blurred = F.gaussian_blur(gray, spacing / 2)
    g = (np.arange(n) - (n - 1) / 2) * spacing
    u, v = np.meshgrid(g, g)
    c, s = np.cos(angles)[:, None, None], np.sin(angles)[:, None, None]
    x = pts[:, 0][:, None, None] + c * u - s * v
    y = pts[:, 1][:, None, None] + s * u + c * v
    patch = bilinear(blurred, x, y).reshape(len(pts), -1)
    patch -= patch.mean(1, keepdims=True)
    patch /= patch.std(1, keepdims=True) + 1e-8
    return patch


def detect_and_describe(gray: np.ndarray, count: int = 500):
    pts, strength = local_maxima(harris(gray))
    pts = anms(pts, strength, count)
    ang = orientations(gray, pts)
    return pts, describe(gray, pts, ang)


def match(d1: np.ndarray, d2: np.ndarray, ratio: float = 0.7) -> np.ndarray:
    """Pairs (i, j) where d2[j] is d1[i]'s nearest neighbour and clearly nearer than the second nearest.

    Lowe's ratio test: on a repeated pattern (a row of identical letters) the best and second-best matches
    are about equally good, and such a match is a coin toss, so it is dropped.
    """
    if len(d1) < 2 or len(d2) < 2:
        return np.zeros((0, 2), int)
    dist = (d1**2).sum(1)[:, None] + (d2**2).sum(1)[None, :] - 2 * d1 @ d2.T
    dist = np.maximum(dist, 0)
    nn = np.argsort(dist, 1)[:, :2]
    best = dist[np.arange(len(d1)), nn[:, 0]]
    second = dist[np.arange(len(d1)), nn[:, 1]]
    ok = np.sqrt(best) < ratio * np.sqrt(second)
    # Keep only mutual best matches.
    back = np.argmin(dist, 0)
    ok &= back[nn[:, 0]] == np.arange(len(d1))
    return np.c_[np.nonzero(ok)[0], nn[ok, 0]]


def angle_wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi
