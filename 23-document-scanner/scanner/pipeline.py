"""Photo in, flat clean page out."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import detect as D
from . import filters as F
from . import homography as Hm
from . import threshold as T
from . import warp as W


@dataclass
class Scan:
    corners: np.ndarray
    found: bool
    size: tuple[int, int]
    aspect: float
    focal: float | None
    H: np.ndarray
    page: np.ndarray  # straightened colour (or grey) page
    output: np.ndarray  # after cleanup in the chosen mode
    timings: dict = field(default_factory=dict)
    detection: D.Detection | None = None


def output_size(corners: np.ndarray, image_size: tuple[int, int], max_side: int = 1400, aspect: float | None = None):
    """Pixel size of the straightened page: the right shape, and about as many pixels as the page covered in
    the photo (so the warp neither throws detail away nor invents it), capped at max_side."""
    if aspect is None:
        aspect, focal = Hm.aspect_ratio(corners, image_size)
    else:
        focal = None
    c = np.asarray(corners, float)
    long_side = max(np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4))
    long_side = min(max_side, max(64.0, long_side))
    if aspect >= 1:
        w, h = long_side, long_side / aspect
    else:
        w, h = long_side * aspect, long_side
    return (int(round(w)), int(round(h))), aspect, focal


def clean(page: np.ndarray, mode: str) -> np.ndarray:
    if mode == "color":
        return T.enhance_color(page) if page.ndim == 3 else T.flatten(page)
    gray = F.to_gray(page)
    if mode == "gray":
        return T.flatten(gray)
    if mode == "raw":
        return page
    return T.scan_bw(gray, method="sauvola")


def scan(
    rgb: np.ndarray,
    corners: np.ndarray | None = None,
    mode: str = "bw",
    max_side: int = 1400,
    aspect: float | None = None,
) -> Scan:
    """Find the page (unless corners are given), straighten it and clean it up."""
    rgb = np.asarray(rgb, float)
    h, w = rgb.shape[:2]
    timings = {}
    t0 = time.perf_counter()
    gray = F.to_gray(rgb)
    det = None
    if corners is None:
        det = D.detect(gray)
        corners, found = det.corners, det.found
        timings.update({f"detect_{k}": v for k, v in det.timings.items()})
    else:
        corners, found = D.order_corners(np.asarray(corners, float)), True
    t1 = time.perf_counter()
    size, asp, focal = output_size(corners, (w, h), max_side, aspect)
    page, H = W.rectify(rgb, corners, size)
    t2 = time.perf_counter()
    out = clean(page, mode)
    t3 = time.perf_counter()
    timings.update({"detect": t1 - t0, "warp": t2 - t1, "clean": t3 - t2, "total": t3 - t0})
    return Scan(corners, found, size, asp, focal, H, page, out, timings, det)
