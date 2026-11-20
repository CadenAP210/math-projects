"""Fake photographs of a QR code, NumPy only: perspective, rotation, uneven light, blur, sensor noise, and
damage such as stains or scratches. Used by the tests and by the web page's camera simulator."""

from __future__ import annotations

import numpy as np

from .reader import apply, homography


def corners_for(rng: np.random.Generator, out: int, angle: float, tilt: float, fill: float = 0.7) -> np.ndarray:
    """Where the symbol's four corners land in the photo: a rotated square with each corner nudged."""
    s = out * fill
    t = np.radians(angle)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * s / 2
    c = square @ R.T + rng.normal(0, tilt * s / 4, (4, 2))
    # Shrink the shape back into frame if the tilt pushed a corner out, keeping a margin for the quiet zone.
    c -= c.mean(0)
    reach = np.abs(c).max()
    limit = out / 2 * 0.86
    if reach > limit:
        c *= limit / reach
    return c + out / 2


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return img
    r = max(1, int(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(img, r, mode="edge")
    rows = sum(k[i] * pad[:, i:i + img.shape[1]] for i in range(2 * r + 1))
    return sum(k[i] * rows[i:i + img.shape[0], :] for i in range(2 * r + 1))


def photograph(modules, corners: np.ndarray, out: int = 480, quiet: int = 4, blur: float = 1.0,
               noise: float = 6.0, light: float = 0.3, rng: np.random.Generator | None = None,
               damage: np.ndarray | None = None) -> np.ndarray:
    """Render the module grid onto paper and photograph it. `corners` are the pixel positions of the
    symbol's own corners (TL, TR, BR, BL); `damage` is an optional (out, out) map of ink in [0, 1]."""
    rng = rng or np.random.default_rng()
    m = np.asarray(modules, float)  # booleans, or ink amounts in [0, 1] for smudged modules
    n = len(m)
    H = homography(np.array([[0, 0], [n, 0], [n, n], [0, n]], float), np.asarray(corners, float))
    yy, xx = np.mgrid[0:out, 0:out]
    pix = np.c_[xx.ravel() + 0.5, yy.ravel() + 0.5]
    mod = apply(np.linalg.inv(H), pix)
    c = np.floor(mod).astype(int)
    inside_code = (c[:, 0] >= 0) & (c[:, 0] < n) & (c[:, 1] >= 0) & (c[:, 1] < n)
    on_paper = (c[:, 0] >= -quiet - 2) & (c[:, 0] < n + quiet + 2) & (c[:, 1] >= -quiet - 2) & (c[:, 1] < n + quiet + 2)
    ink = np.zeros(len(pix))
    ink[inside_code] = m[c[inside_code, 1], c[inside_code, 0]]
    img = np.where(on_paper, 238.0, 150.0)  # white paper on a grey desk
    img = (img - (238.0 - 25.0) * ink).reshape(out, out)
    if damage is not None:
        img = img * (1 - damage) + 70.0 * damage
    u, v = xx / out, yy / out
    img = img * (1 - light * (0.5 + 0.5 * np.sin(3.1 * u + 1.7 * v + 0.4)))
    img = _blur(img, blur) + rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255)


def stain(out: int, centre, radius: float, strength: float = 0.6) -> np.ndarray:
    """A coffee ring: a soft disc that is darker at its rim."""
    yy, xx = np.mgrid[0:out, 0:out]
    d = np.hypot(xx - centre[0], yy - centre[1]) / radius
    body = np.clip(1.15 - d, 0, 1) ** 0.5 * 0.55
    rim = np.exp(-((d - 0.95) / 0.07) ** 2) * 0.45
    return np.clip((body + rim) * strength, 0, 1)


def scratch(out: int, a, b, width: float) -> np.ndarray:
    """A straight stroke of ink from a to b."""
    yy, xx = np.mgrid[0:out, 0:out]
    p = np.stack([xx, yy], -1).astype(float)
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.clip(((p - a) @ (b - a)) / max(1e-9, (b - a) @ (b - a)), 0, 1)
    d = np.linalg.norm(p - (a + t[..., None] * (b - a)), axis=-1)
    return np.clip(1.2 - d / width, 0, 1)
