"""Straight lines: the Hough transform, line intersections, and robust line fitting with RANSAC.

A line is stored in normal form (rho, theta): the points (x, y) with x cos(theta) + y sin(theta) = rho, where
theta in [0, pi) is the direction of the line's normal. Unlike y = mx + b this handles vertical lines, and the
two numbers live in a bounded box, which is what lets the Hough transform vote in an array.
"""

from __future__ import annotations

import math

import numpy as np


def hough(
    edges: np.ndarray,
    gx: np.ndarray | None = None,
    gy: np.ndarray | None = None,
    n_theta: int = 180,
    window_deg: float | None = 6.0,
    origin: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vote in (rho, theta) space. Returns (accumulator[theta, rho], rho values, theta values).

    Every edge pixel lies on one line for each theta, at rho = (x - ox) cos theta + (y - oy) sin theta, so it
    adds one vote along a sinusoid. Collinear pixels' sinusoids all pass through their line's (rho, theta), so
    lines show up as peaks. Rho is in 1-pixel bins.

    With gradients and a window, a pixel only votes for theta within window_deg of its own gradient direction
    (the edge normal). That cuts the work by 180 / (2 window) and removes most of the background votes, since a
    pixel on a vertical edge can't belong to a horizontal line.
    """
    ys, xs = np.nonzero(edges)
    xs = xs - origin[0]
    ys = ys - origin[1]
    h, w = edges.shape
    R = int(math.ceil(math.hypot(max(origin[0], w - origin[0]), max(origin[1], h - origin[1])))) + 1
    thetas = np.arange(n_theta) * (math.pi / n_theta)
    rhos = np.arange(-R, R + 1, dtype=float)
    acc = np.zeros((n_theta, 2 * R + 1))
    if xs.size == 0:
        return acc, rhos, thetas
    if gx is not None and window_deg is not None:
        e = np.nonzero(edges)
        normal = np.arctan2(gy[e], gx[e]) % math.pi
        centre = np.round(normal / math.pi * n_theta).astype(int)
        k = int(round(window_deg / 180 * n_theta))
        offs = np.arange(-k, k + 1)
        ti = (centre[:, None] + offs[None, :]) % n_theta
        xx = np.repeat(xs[:, None], len(offs), 1)
        yy = np.repeat(ys[:, None], len(offs), 1)
        ti, xx, yy = ti.ravel(), xx.ravel(), yy.ravel()
    else:
        ti = np.tile(np.arange(n_theta), xs.size)
        xx = np.repeat(xs, n_theta)
        yy = np.repeat(ys, n_theta)
    rho = xx * np.cos(thetas[ti]) + yy * np.sin(thetas[ti])
    ri = np.round(rho).astype(int) + R
    acc +=np.bincount(ti * (2 * R + 1) + ri, minlength=acc.size).reshape(acc.shape)
    return acc, rhos, thetas


def hough_peaks(
    acc: np.ndarray, rhos: np.ndarray, thetas: np.ndarray, count: int = 12, rho_gap: int = 8, theta_gap: int = 4,
    min_votes: float = 0.0,
) -> list[tuple[float, float, float]]:
    """The strongest `count` lines as (rho, theta, votes), suppressing neighbours of each pick.

    Theta wraps around: (rho, theta + pi) is the same line as (-rho, theta), so the box around a pick near
    theta = 0 continues at the far end of the theta axis with rho mirrored.
    """
    a = acc.copy()
    n_t, n_r = a.shape
    out = []
    for _ in range(count):
        i = int(np.argmax(a))
        t, r = divmod(i, n_r)
        v = a[t, r]
        if v <= min_votes or v <= 0:
            break
        out.append((float(rhos[r]), float(thetas[t]), float(v)))
        for dt in range(-theta_gap, theta_gap + 1):
            tt = t + dt
            rr = r
            if tt < 0 or tt >= n_t:
                tt %= n_t
                rr = n_r - 1 - r  # mirrored rho (rho bins are symmetric about 0)
            a[tt, max(rr - rho_gap, 0) : rr + rho_gap + 1] = 0
    return out


def intersect(l1: tuple[float, float], l2: tuple[float, float]) -> np.ndarray | None:
    """Where two (rho, theta) lines meet. In homogeneous coordinates a line is (cos t, sin t, -rho) and the
    meeting point of two lines is their cross product."""
    a = np.array([math.cos(l1[1]), math.sin(l1[1]), -l1[0]])
    b = np.array([math.cos(l2[1]), math.sin(l2[1]), -l2[0]])
    p = np.cross(a, b)
    if abs(p[2]) < 1e-9:
        return None
    return p[:2] / p[2]


def angle_between(t1: float, t2: float) -> float:
    """Unsigned angle in [0, pi/2] between two line directions."""
    d = abs(t1 - t2) % math.pi
    return min(d, math.pi - d)


def fit_line_tls(pts: np.ndarray) -> tuple[float, float]:
    """Total least squares: the line minimising the sum of squared perpendicular distances. Its normal is the
    eigenvector of the scatter matrix with the smaller eigenvalue, and it passes through the centroid."""
    c = pts.mean(0)
    d = pts - c
    _, vecs = np.linalg.eigh(d.T @ d)
    n = vecs[:, 0]
    theta = math.atan2(n[1], n[0])
    rho = float(c @ n)
    if theta < 0:
        theta += math.pi
        rho = -rho
    if theta >= math.pi:
        theta -= math.pi
        rho = -rho
    return rho, theta


def point_line_distance(pts: np.ndarray, line: tuple[float, float]) -> np.ndarray:
    rho, t = line
    return np.abs(pts[:, 0] * math.cos(t) + pts[:, 1] * math.sin(t) - rho)


def fit_line_ransac(
    pts: np.ndarray, threshold: float = 1.5, iters: int = 200, seed: int = 0
) -> tuple[tuple[float, float] | None, np.ndarray]:
    """Fit a line to points of which many may be clutter (a shadow, a pen, the edge of a book).

    Pick two points, draw the line through them, count points within `threshold` pixels, keep the best, then
    refit to its inliers by total least squares. Returns (line, inlier mask).
    """
    pts = np.asarray(pts, float)
    n = len(pts)
    if n < 2:
        return None, np.zeros(n, bool)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, iters)
    j = rng.integers(0, n, iters)
    keep = i != j
    i, j = i[keep], j[keep]
    d = pts[j] - pts[i]
    norm = np.hypot(d[:, 0], d[:, 1])
    ok = norm > 1e-9
    i, j, d, norm = i[ok], j[ok], d[ok], norm[ok]
    if len(i) == 0:
        return None, np.zeros(n, bool)
    nx, ny = -d[:, 1] / norm, d[:, 0] / norm
    rho = nx * pts[i, 0] + ny * pts[i, 1]
    # All hypotheses at once: distance of every point to every candidate line.
    dist = np.abs(pts[:, 0:1] * nx[None, :] + pts[:, 1:2] * ny[None, :] - rho[None, :])
    counts = (dist < threshold).sum(0)
    best = int(np.argmax(counts))
    inl = dist[:, best] < threshold
    line = fit_line_tls(pts[inl])
    inl = point_line_distance(pts, line) < threshold
    if inl.sum() >= 2:
        line = fit_line_tls(pts[inl])
    return line, inl
