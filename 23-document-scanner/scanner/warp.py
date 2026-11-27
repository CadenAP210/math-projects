"""Inverse-mapping warps with bilinear interpolation."""

from __future__ import annotations

import numpy as np

from . import homography as Hm


def bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """Sample img at real-valued positions. Pixel (i, j) has its centre at x = j, y = i.

    Each sample is a weighted mean of the four surrounding pixels, weights (1 - fx)(1 - fy), fx(1 - fy),
    (1 - fx) fy and fx fy. Samples outside the image (by more than half a pixel) get `fill`; within that half
    pixel the edge pixel is repeated.
    """
    img = np.asarray(img, float)
    h, w = img.shape[:2]
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    inside = (x >= -0.5) & (x <= w - 0.5) & (y >= -0.5) & (y <= h - 0.5)
    xc = np.clip(x, 0, w - 1)
    yc = np.clip(y, 0, h - 1)
    x0 = np.minimum(np.floor(xc).astype(np.intp), max(w - 2, 0))
    y0 = np.minimum(np.floor(yc).astype(np.intp), max(h - 2, 0))
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = xc - x0
    fy = yc - y0
    if img.ndim == 3:
        fx = fx[..., None]
        fy = fy[..., None]
        inside_b = inside[..., None]
    else:
        inside_b = inside
    top = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    bottom = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    out = top * (1 - fy) + bottom * fy
    return np.where(inside_b, out, fill)


def warp_perspective(img: np.ndarray, H: np.ndarray, size: tuple[int, int], fill: float = 0.0) -> np.ndarray:
    """Output image of size (width, height) with out(p) = img(H^-1 p).

    Inverse mapping: walk the output grid, ask where each pixel came from, and interpolate there. Forward
    mapping (pushing source pixels out) leaves holes wherever the warp stretches the image.
    """
    w, h = size
    Hinv = np.linalg.inv(np.asarray(H, float))
    xs, ys = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    pts = np.stack([xs.ravel(), ys.ravel()], 1)
    src = Hm.apply(Hinv, pts)
    sx = src[:, 0].reshape(h, w)
    sy = src[:, 1].reshape(h, w)
    return bilinear(img, sx, sy, fill)


def rectify(img: np.ndarray, corners: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Map the quadrilateral corners (tl, tr, br, bl) onto a size[0] x size[1] rectangle.

    Corners sit on the page's outer boundary, which is the outer edge of the corner pixels of the result, so
    they go to (-0.5, -0.5) ... (w - 0.5, h - 0.5) rather than to pixel centres.
    """
    w, h = size
    dst = np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])
    H = Hm.dlt(np.asarray(corners, float), dst)
    return warp_perspective(img, H, size, fill=255.0), H
