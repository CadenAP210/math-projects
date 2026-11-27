"""How good is a detected page outline? The SmartDoc 2015 competition's measure, and plain corner distances."""

from __future__ import annotations

import numpy as np

from . import homography as Hm


def polygon_area(p: np.ndarray) -> float:
    """Shoelace formula."""
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _ccw(p: np.ndarray) -> np.ndarray:
    x, y = p[:, 0], p[:, 1]
    signed = float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return p if signed > 0 else p[::-1]


def clip_convex(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman: intersect a polygon with a convex one by cutting it with each clip edge's half-plane
    in turn. Both polygons are taken counter-clockwise."""
    out = [tuple(p) for p in _ccw(np.asarray(subject, float))]
    c = _ccw(np.asarray(clip, float))
    for i in range(len(c)):
        a, b = c[i], c[(i + 1) % len(c)]
        side = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        inp, out = out, []
        if not inp:
            break
        prev = inp[-1]
        for cur in inp:
            sc, sp = side(cur), side(prev)
            if sc >= 0:
                if sp < 0:
                    t = sp / (sp - sc)
                    out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
                out.append(cur)
            elif sp >= 0:
                t = sp / (sp - sc)
                out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
            prev = cur
    return np.array(out) if out else np.zeros((0, 2))


def iou(p: np.ndarray, q: np.ndarray) -> float:
    """Intersection over union of two convex polygons."""
    inter = clip_convex(p, q)
    ia = polygon_area(inter) if len(inter) >= 3 else 0.0
    union = polygon_area(p) + polygon_area(q) - ia
    return ia / union if union > 0 else 0.0


def smartdoc_jaccard(detected: np.ndarray, truth: np.ndarray, page_size: tuple[float, float]) -> float:
    """SmartDoc 2015's score. Both outlines are mapped into the page's own frame (truth -> the page rectangle,
    page_size in mm), then compared there by intersection over union. Measuring in the page frame means a page
    far from the camera, which covers few pixels, counts as much as a close one."""
    w, h = page_size
    rect = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    H = Hm.dlt(np.asarray(truth, float), rect)
    return iou(Hm.apply(H, np.asarray(detected, float)), rect)


def corner_errors(detected: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(detected, float) - np.asarray(truth, float), axis=1)
