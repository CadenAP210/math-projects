"""Panorama stitching: the homography idea applied to two overlapping photos instead of a page and a rectangle.

Two photos of the same flat surface, or two photos taken by a camera turning about its centre, are related by
a homography. Find features in both, match them, let RANSAC pick the homography most matches agree on, warp
the second photo into the first one's frame, and blend across the overlap.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import features as Fe
from . import filters as F
from . import homography as Hm
from .warp import bilinear


@dataclass
class Pair:
    H: np.ndarray | None  # maps image b's pixels into image a
    pts_a: np.ndarray
    pts_b: np.ndarray
    matches: np.ndarray
    inliers: np.ndarray
    iterations: int
    timings: dict = field(default_factory=dict)


def register(gray_a: np.ndarray, gray_b: np.ndarray, count: int = 500, threshold: float = 2.0, seed: int = 0) -> Pair:
    t0 = time.perf_counter()
    pa, da = Fe.detect_and_describe(gray_a, count)
    pb, db = Fe.detect_and_describe(gray_b, count)
    t1 = time.perf_counter()
    m = Fe.match(da, db)
    t2 = time.perf_counter()
    if len(m) < 4:
        return Pair(None, pa, pb, m, np.zeros(len(m), bool), 0, {"features": t1 - t0, "match": t2 - t1})
    H, inl, it = Hm.ransac(pb[m[:, 1]], pa[m[:, 0]], threshold=threshold, seed=seed)
    t3 = time.perf_counter()
    return Pair(H, pa, pb, m, inl, it, {"features": t1 - t0, "match": t2 - t1, "ransac": t3 - t2})


def _weight(h: int, w: int) -> np.ndarray:
    """Feathering weight: 1 at the centre falling linearly to 0 at the border, so a seam fades in gradually
    instead of showing as a hard line."""
    y = 1 - np.abs(np.linspace(-1, 1, h))
    x = 1 - np.abs(np.linspace(-1, 1, w))
    return np.outer(y, x) + 1e-6


def composite(
    img_a: np.ndarray, img_b: np.ndarray, H: np.ndarray, max_pixels: int = 4_000_000, fill: float = 255.0
):
    """Paint both images onto one canvas in a's frame. Returns (canvas, offset of a's origin in the canvas).
    Canvas pixels neither photo covers get `fill` (NaN lets a caller make them transparent)."""
    ha, wa = img_a.shape[:2]
    hb, wb = img_b.shape[:2]
    cb = Hm.apply(H, np.array([[0, 0], [wb - 1, 0], [wb - 1, hb - 1], [0, hb - 1]], float))
    allc = np.vstack([cb, [[0, 0], [wa - 1, ha - 1]]])
    x0, y0 = np.floor(allc.min(0)).astype(int)
    x1, y1 = np.ceil(allc.max(0)).astype(int)
    W, Hh = x1 - x0 + 1, y1 - y0 + 1
    if W * Hh > max_pixels:
        raise ValueError("the second photo warps to an enormous area; the match is probably wrong")
    xs, ys = np.meshgrid(np.arange(W) + x0, np.arange(Hh) + y0)
    pts = np.c_[xs.ravel(), ys.ravel()].astype(float)
    # Image a needs no warp, just a shift onto the canvas.
    wa_map = np.zeros((Hh, W))
    wa_map[-y0 : -y0 + ha, -x0 : -x0 + wa] = _weight(ha, wa)
    acc = np.zeros((Hh, W) + img_a.shape[2:])
    sub = acc[-y0 : -y0 + ha, -x0 : -x0 + wa]
    sub += np.asarray(img_a, float) * (wa_map[-y0 : -y0 + ha, -x0 : -x0 + wa][..., None] if img_a.ndim == 3 else wa_map[-y0 : -y0 + ha, -x0 : -x0 + wa])
    # Image b: inverse mapping through H^-1, as in the page warp.
    src = Hm.apply(np.linalg.inv(H), pts)
    sx, sy = src[:, 0].reshape(Hh, W), src[:, 1].reshape(Hh, W)
    inside = (sx >= 0) & (sx <= wb - 1) & (sy >= 0) & (sy <= hb - 1)
    wb_map = np.where(inside, bilinear(_weight(hb, wb), sx, sy), 0.0)
    vals = bilinear(np.asarray(img_b, float), sx, sy)
    acc += vals * (wb_map[..., None] if img_b.ndim == 3 else wb_map)
    total = wa_map + wb_map
    out = acc / np.maximum(total, 1e-9)[..., None] if img_a.ndim == 3 else acc / np.maximum(total, 1e-9)
    empty = total <= 1e-6
    out[empty] = fill
    return out, (-x0, -y0)


def stitch(rgb_a: np.ndarray, rgb_b: np.ndarray, work_side: int = 640, seed: int = 0):
    """Register on downsized grey copies (fast, and plenty for a homography), then scale H back up."""
    ga, gb = F.to_gray(rgb_a), F.to_gray(rgb_b)
    s = min(1.0, work_side / max(ga.shape))
    sa = F.resize(ga, s) if s < 1 else ga
    sb = F.resize(gb, s) if s < 1 else gb
    pair = register(sa, sb, seed=seed)
    if pair.H is None:
        return pair, None, None
    S = np.array([[s, 0, 0.5 * s - 0.5], [0, s, 0.5 * s - 0.5], [0, 0, 1.0]])  # full -> small pixel centres
    H_full = np.linalg.inv(S) @ pair.H @ S
    canvas, offset = composite(rgb_a, rgb_b, H_full)
    return pair, canvas, H_full
