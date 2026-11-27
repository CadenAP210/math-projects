"""Convolution, Gaussian blur, Sobel gradients and Canny edges.

Images are 2-D float arrays. Borders follow OpenCV's default (BORDER_REFLECT_101: ...cba|abcd|dcb...), which
is NumPy's "reflect" padding, so the results can be compared with cv2 pixel for pixel.
"""

from __future__ import annotations

import math

import numpy as np

_PAD = {"reflect101": "reflect", "replicate": "edge", "constant": "constant"}


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luma, the weights cv2.cvtColor uses for RGB to grey."""
    rgb = np.asarray(rgb, float)
    if rgb.ndim == 2:
        return rgb
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def correlate2d(img: np.ndarray, kernel: np.ndarray, border: str = "reflect101") -> np.ndarray:
    """out[y, x] = sum_ij kernel[i, j] * img[y + i - cy, x + j - cx]. This is what cv2.filter2D computes.

    One shifted copy of the image per kernel entry, so the work is (kernel size) x (image size) but every step
    is a whole-array NumPy operation.
    """
    img = np.asarray(img, float)
    k = np.asarray(kernel, float)
    kh, kw = k.shape
    cy, cx = kh // 2, kw // 2
    padded = np.pad(img, ((cy, kh - 1 - cy), (cx, kw - 1 - cx)), mode=_PAD[border])
    h, w = img.shape
    out = np.zeros((h, w))
    for i in range(kh):
        for j in range(kw):
            if k[i, j] != 0.0:
                out += k[i, j] * padded[i : i + h, j : j + w]
    return out


def convolve2d(img: np.ndarray, kernel: np.ndarray, border: str = "reflect101") -> np.ndarray:
    """True convolution: the kernel is flipped in both directions before sliding it over the image."""
    return correlate2d(img, np.asarray(kernel, float)[::-1, ::-1], border)


def separable(img: np.ndarray, kx: np.ndarray, ky: np.ndarray, border: str = "reflect101") -> np.ndarray:
    """Correlate with the outer product ky kx^T as two 1-D passes: 2k work per pixel instead of k^2."""
    kx = np.asarray(kx, float).ravel()
    ky = np.asarray(ky, float).ravel()
    tmp = correlate2d(img, kx[None, :], border)
    return correlate2d(tmp, ky[:, None], border)


def gaussian_kernel(sigma: float, ksize: int | None = None) -> np.ndarray:
    """Sampled, normalised 1-D Gaussian. The default size is OpenCV's rule for float images, round(8 sigma + 1)
    made odd, so the kernel reaches 4 sigma on each side."""
    if ksize is None:
        ksize = int(round(sigma * 8 + 1)) | 1
    x = np.arange(ksize) - (ksize - 1) / 2
    g = np.exp(-(x**2) / (2 * sigma**2))
    return g / g.sum()


def gaussian_blur(img: np.ndarray, sigma: float, ksize: int | None = None, border: str = "reflect101") -> np.ndarray:
    g = gaussian_kernel(sigma, ksize)
    return separable(img, g, g, border)


SOBEL_SMOOTH = np.array([1.0, 2.0, 1.0])
SOBEL_DIFF = np.array([-1.0, 0.0, 1.0])


def sobel(img: np.ndarray, border: str = "reflect101") -> tuple[np.ndarray, np.ndarray]:
    """(gx, gy): the 3x3 Sobel derivatives, a central difference along one axis and [1 2 1] smoothing along the
    other. Same sign convention as cv2.Sobel: gx grows to the right, gy grows downward."""
    gx = separable(img, SOBEL_DIFF, SOBEL_SMOOTH, border)
    gy = separable(img, SOBEL_SMOOTH, SOBEL_DIFF, border)
    return gx, gy


def resize(img: np.ndarray, scale: float) -> np.ndarray:
    """Shrink (scale < 1) or enlarge an image. When shrinking, blur first so the samples don't alias."""
    img = np.asarray(img, float)
    if scale < 1:
        sigma = 0.5 * math.sqrt(max(1 / scale**2 - 1, 0))
        if sigma > 0.2:
            blurred = [gaussian_blur(img[..., c], sigma) for c in range(img.shape[2])] if img.ndim == 3 else None
            img = np.stack(blurred, -1) if blurred is not None else gaussian_blur(img, sigma)
    h, w = img.shape[:2]
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    # Pixel centres map as (x + 0.5) / scale - 0.5, the same convention as cv2.resize.
    ys = (np.arange(nh) + 0.5) * (h / nh) - 0.5
    xs = (np.arange(nw) + 0.5) * (w / nw) - 0.5
    from .warp import bilinear

    gx, gy = np.meshgrid(xs, ys)
    return bilinear(img, gx, gy)


def nonmax_suppress(mag: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Keep a pixel only where its gradient magnitude beats both neighbours across the edge. The gradient
    direction is rounded to one of four: 0, 45, 90 or 135 degrees."""
    h, w = mag.shape
    angle = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    sector = np.round(angle / 45.0).astype(int) % 4
    p = np.pad(mag, 1)
    centre = p[1:-1, 1:-1]
    offsets = {0: (0, 1), 1: (1, 1), 2: (1, 0), 3: (1, -1)}
    keep = np.zeros((h, w), bool)
    for s, (dy, dx) in offsets.items():
        a = p[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        b = p[1 - dy : 1 - dy + h, 1 - dx : 1 - dx + w]
        # >= on one side and > on the other so a two-pixel-wide plateau keeps exactly one pixel.
        keep |= (sector == s) & (centre >= a) & (centre > b)
    return np.where(keep, mag, 0.0)


def _dilate8(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1)
    h, w = mask.shape
    out = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                out |= p[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
    return out


def hysteresis(thin: np.ndarray, low: float, high: float) -> np.ndarray:
    """Strong pixels (> high) are edges; weak ones (> low) are edges if they connect to a strong one."""
    weak = (thin >= low) & (thin > 0)
    edges = (thin >= high) & (thin > 0)
    while True:
        grown = _dilate8(edges) & weak
        if grown.sum() == edges.sum():
            return grown
        edges = grown


def canny(img: np.ndarray, sigma: float = 1.4, low: float | None = None, high: float | None = None):
    """Canny edge detector. Without thresholds, high is the 90th percentile of the thinned edge strengths and
    low is 40% of it, which adapts to dim photos. Returns (edges, gx, gy) so callers can reuse the gradients."""
    smooth = gaussian_blur(img, sigma) if sigma > 0 else np.asarray(img, float)
    gx, gy = sobel(smooth)
    mag = np.hypot(gx, gy)
    thin = nonmax_suppress(mag, gx, gy)
    if high is None:
        vals = thin[thin > 0]
        high = float(np.percentile(vals, 90)) if vals.size else 1.0
    if low is None:
        low = 0.4 * high
    return hysteresis(thin, low, high), gx, gy
