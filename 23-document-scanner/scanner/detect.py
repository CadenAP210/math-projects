"""Find the four corners of a page in a photo.

1. Shrink the photo so its long side is about 480 pixels, blur, and run Canny.
2. Hough transform: the strongest straight lines become candidate page sides.
3. Every choice of two roughly parallel pairs of lines makes a quadrilateral. Score each one by how much of its
   outline lies on real edges whose brightness changes the same way all round (page lighter than the table,
   or darker, but not both), and keep the best.
4. Back at full resolution, collect edge pixels in a thin band around each side and fit the side again with
   RANSAC, so a shadow or an object touching the page can't drag it off. The corners are where the refitted
   sides meet.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from . import filters as F
from . import lines as L


# Scores are (edge-supported perimeter x contrast consistency) / sqrt(image area). A page covering 4% of the
# frame with every side fully supported scores 0.8; noise and texture score under 0.2.
MIN_SCORE = 0.4


@dataclass
class Detection:
    corners: np.ndarray  # (4, 2) tl, tr, br, bl in full-resolution pixels
    found: bool
    score: float = 0.0
    lines: list = field(default_factory=list)  # candidate Hough lines at detection scale, for display
    sides: list = field(default_factory=list)  # (rho, theta) of the four chosen sides at detection scale
    scale: float = 1.0  # detection image = scale * original
    inliers: list = field(default_factory=list)  # per side: (points, inlier mask) from the RANSAC refit
    timings: dict = field(default_factory=dict)


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Sort four points as top-left, top-right, bottom-right, bottom-left (clockwise on screen)."""
    pts = np.asarray(pts, float)
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]  # clockwise on screen, since y points down
    start = int(np.argmin(pts.sum(1)))
    return np.roll(pts, -start, 0)


def is_convex(q: np.ndarray) -> bool:
    cross = []
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        cross.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    cross = np.array(cross)
    return bool(np.all(cross > 0) or np.all(cross < 0))


def polygon_area(q: np.ndarray) -> float:
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _side_support(q, edges_d, gx, gy, samples=48):
    """For each side of q: the fraction of points along it that sit on an edge whose gradient is roughly
    perpendicular to the side, and the mean signed contrast across the side (positive = brighter inside)."""
    h, w = edges_d.shape
    centre = q.mean(0)
    fracs, signs = [], []
    t = (np.arange(samples) + 0.5) / samples
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        p = a[None, :] + t[:, None] * (b - a)[None, :]
        d = b - a
        length = math.hypot(*d)
        n = np.array([-d[1], d[0]]) / (length + 1e-12)
        if np.dot(centre - (a + b) / 2, n) < 0:
            n = -n  # point the normal into the quadrilateral
        xi = np.round(p[:, 0]).astype(int)
        yi = np.round(p[:, 1]).astype(int)
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        on = np.zeros(samples, bool)
        sgn = np.zeros(samples)
        if ok.any():
            gxs, gys = gx[yi[ok], xi[ok]], gy[yi[ok], xi[ok]]
            g = np.hypot(gxs, gys) + 1e-12
            along = (gxs * n[0] + gys * n[1]) / g  # +1: gets brighter going inward
            on[ok] = edges_d[yi[ok], xi[ok]] & (np.abs(along) > 0.8)
            sgn[ok] = np.sign(along)
        fracs.append(on.mean())
        signs.append(sgn[on].mean() if on.any() else 0.0)
    return np.array(fracs), np.array(signs)


def _score(q, edges_d, gx, gy, img_area):
    fracs, signs = _side_support(q, edges_d, gx, gy)
    if fracs.min() < 0.3:
        return -1.0
    lengths = np.array([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)])
    # The contrast must have the same sign on all four sides: a page is lighter (or darker) than what is
    # around it everywhere. Rows of text give edges of both signs and score near zero here.
    s = signs.mean()
    consistency = max(0.0, min(abs(signs).min(), abs(s))) if np.all(np.sign(signs) == np.sign(s)) else 0.0
    return float((fracs * lengths).sum() * consistency / math.sqrt(img_area))


def find_quad(gray_small: np.ndarray, n_lines: int = 14, sigma: float = 1.6):
    """Search the small image for the best page quadrilateral. Returns (quad or None, score, lines, sides)."""
    h, w = gray_small.shape
    edges, gx, gy = F.canny(gray_small, sigma=sigma)
    edges_d = F._dilate8(F._dilate8(edges))  # allow 2 px of slack when checking support
    acc, rhos, thetas = L.hough(edges, gx, gy)
    peaks = L.hough_peaks(acc, rhos, thetas, count=n_lines, rho_gap=6, theta_gap=3)
    cand = [(r, t) for r, t, _ in peaks]
    pairs = []
    for i, j in itertools.combinations(range(len(cand)), 2):
        a, b = cand[i], cand[j]
        if L.angle_between(a[1], b[1]) < math.radians(35):
            pairs.append((i, j))
    best, best_score, best_sides = None, MIN_SCORE, None
    margin = 0.08 * max(h, w)
    for (i, j), (k, m) in itertools.combinations(pairs, 2):
        if len({i, j, k, m}) < 4:
            continue
        if L.angle_between(cand[i][1], cand[k][1]) < math.radians(40):
            continue
        pts = [L.intersect(cand[a], cand[b]) for a, b in ((i, k), (k, j), (j, m), (m, i))]
        if any(p is None for p in pts):
            continue
        q = np.array(pts)
        if np.any(q[:, 0] < -margin) or np.any(q[:, 0] > w + margin) or np.any(q[:, 1] < -margin) or np.any(
            q[:, 1] > h + margin
        ):
            continue
        q = order_corners(q)
        if not is_convex(q):
            continue
        area = polygon_area(q)
        if area < 0.04 * w * h:
            continue
        s = _score(q, edges_d, gx, gy, w * h)
        if s > best_score:
            best, best_score, best_sides = q, s, [cand[i], cand[j], cand[k], cand[m]]
    return best, best_score, cand, best_sides


def subpixel(mag: np.ndarray, xs: np.ndarray, ys: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Move each edge pixel to where the gradient magnitude actually peaks across the edge.

    Canny marks whole pixels, so a straight edge lying between two pixel rows is reported on one of them and
    every fitted side ends up shifted by up to half a pixel. Fitting a parabola through the magnitude one step
    behind, at, and one step ahead of the pixel (along the gradient u) puts the vertex at offset
    (m- - m+) / (2 (m- - 2 m0 + m+)), which recovers the edge to a few hundredths of a pixel.
    """
    from .warp import bilinear

    x = xs.astype(float)
    y = ys.astype(float)
    m0 = mag[ys, xs]
    mm = bilinear(mag, x - u[:, 0], y - u[:, 1])
    mp = bilinear(mag, x + u[:, 0], y + u[:, 1])
    den = mm - 2 * m0 + mp
    off = np.where(den < -1e-9, 0.5 * (mm - mp) / np.where(den < -1e-9, den, 1.0), 0.0)
    off = np.clip(off, -0.5, 0.5)
    return np.c_[x + off * u[:, 0], y + off * u[:, 1]]


def refine(gray: np.ndarray, quad: np.ndarray, band: float = 6.0, seed: int = 0):
    """Refit each side of `quad` (full-resolution coordinates) to the edge pixels near it, using RANSAC.

    Only a strip around the page outline is filtered, so this costs far less than running Canny on the whole
    photo. Returns (corners, per-side (points, inlier mask)).
    """
    h, w = gray.shape
    x0 = int(max(0, math.floor(quad[:, 0].min() - band - 8)))
    x1 = int(min(w, math.ceil(quad[:, 0].max() + band + 8)))
    y0 = int(max(0, math.floor(quad[:, 1].min() - band - 8)))
    y1 = int(min(h, math.ceil(quad[:, 1].max() + band + 8)))
    crop = gray[y0:y1, x0:x1]
    # Thinned gradient, but no global threshold: inside the page, text can be far more contrasty than the
    # page border, so each side sets its own threshold from the pixels in its band.
    gx, gy = F.sobel(F.gaussian_blur(crop, 1.2))
    mag = np.hypot(gx, gy)
    thin = F.nonmax_suppress(mag, gx, gy)
    ys, xs = np.nonzero(thin > 0)
    g = np.c_[gx[ys, xs], gy[ys, xs]]
    gnorm = np.hypot(g[:, 0], g[:, 1]) + 1e-12
    strength = thin[ys, xs]
    pts = subpixel(mag, xs, ys, g / gnorm[:, None]) + [x0, y0]
    lines, info = [], []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        d = b - a
        length = math.hypot(*d)
        u = d / length
        n = np.array([-u[1], u[0]])
        rel = pts - a
        along = rel @ u
        across = rel @ n
        # Skip the ends: near a corner the other side's pixels would also be in the band.
        near = (np.abs(across) < band) & (along > 0.04 * length) & (along < 0.96 * length)
        near &= np.abs((g @ n) / gnorm) > 0.85
        if near.sum() >= 10:
            near &= strength >= 0.3 * np.percentile(strength[near], 90)
        sp = pts[near]
        if len(sp) < 10:
            rho = float(a @ n)
            lines.append((rho, math.atan2(n[1], n[0])))
            info.append((sp, np.zeros(len(sp), bool)))
            continue
        line, inl = L.fit_line_ransac(sp, threshold=1.5, iters=200, seed=seed + i)
        lines.append(line)
        info.append((sp, inl))
    corners = []
    for i in range(4):
        p = L.intersect(lines[i - 1], lines[i])
        corners.append(p if p is not None else quad[i])
    return np.array(corners), info


def detect(gray: np.ndarray, target: int = 480, refine_sides: bool = True, seed: int = 0) -> Detection:
    """Find the page in a greyscale photo (any size). Falls back to the whole frame if nothing fits."""
    import time

    t0 = time.perf_counter()
    h, w = gray.shape
    scale = min(1.0, target / max(h, w))
    small = F.resize(gray, scale) if scale < 1 else np.asarray(gray, float)
    t1 = time.perf_counter()
    quad, score, cand, sides = find_quad(small)
    t2 = time.perf_counter()
    timings = {"resize": t1 - t0, "search": t2 - t1}
    if quad is None:
        full = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)
        return Detection(full, False, 0.0, cand, [], scale, [], timings)
    # Small-image pixel centre x maps to full-image (x + 0.5) / scale - 0.5.
    coarse = (quad + 0.5) / scale - 0.5
    info = []
    if refine_sides:
        refined, info = refine(gray, coarse, band=max(4.0, 2.5 / scale), seed=seed)
        # Accept the refit only if it stays close to the coarse answer; otherwise RANSAC latched on to
        # something else in the band.
        if np.all(np.isfinite(refined)) and np.max(np.linalg.norm(refined - coarse, axis=1)) < 6 / scale:
            coarse = refined
    timings["refine"] = time.perf_counter() - t2
    return Detection(order_corners(coarse), True, score, cand, sides, scale, info, timings)
