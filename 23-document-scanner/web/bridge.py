"""The web page's entry points. Each takes and returns plain JSON-friendly values.

Images cross from the page as base64 bytes (RGBA from a canvas) and go back as base64 grey or RGB bytes. The
current photo stays here in Python, so moving a corner or changing a setting doesn't resend it.
"""

from __future__ import annotations

import base64
import json
import math
import time

import numpy as np

from scanner import detect as D
from scanner import filters as F
from scanner import homography as Hm
from scanner import lines as L
from scanner import pdf as PDF
from scanner import pipeline as P
from scanner import stitch as S
from scanner import threshold as T
from scanner import warp as W

_cache: dict = {"pages": []}


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


def _decode(image: dict) -> np.ndarray:
    raw = np.frombuffer(base64.b64decode(image["data"]), np.uint8)
    w, h = int(image["width"]), int(image["height"])
    return raw.reshape(h, w, -1)[..., :3].astype(float)


def _encode(img: np.ndarray) -> dict:
    a = np.clip(np.round(img), 0, 255).astype(np.uint8)
    return {
        "width": int(a.shape[1]),
        "height": int(a.shape[0]),
        "channels": 1 if a.ndim == 2 else a.shape[2],
        "data": base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii"),
    }


def _pts(a) -> list:
    return np.round(np.asarray(a, float), 3).tolist()


def _line_full(line, s):
    """A (rho, theta) line found on the shrunken image, in full-image pixels. Pixel centres map as
    x_full = (x_small + 0.5) / s - 0.5."""
    rho, t = line
    c, si = math.cos(t), math.sin(t)
    return [(rho + 0.5 * (c + si)) / s - 0.5 * (c + si), t]


def warm():
    small = np.full((40, 60), 100.0)
    small[10:30, 15:45] = 220
    D.detect(small)
    return {"ok": True}


# ------------------------------------------------------------------------------------------------ scanning


def load(image: dict, name: str = "photo"):
    """Keep a photo for the calls that follow, and find the page in it."""
    t0 = time.perf_counter()
    rgb = _decode(image)
    _cache["photo"] = rgb
    _cache["gray"] = F.to_gray(rgb)
    _cache["name"] = name
    t1 = time.perf_counter()
    det = D.detect(_cache["gray"])
    _cache["detection"] = det
    out = {
        "decode_ms": round((t1 - t0) * 1000, 1),
        "found": det.found,
        "score": round(det.score, 3),
        "corners": _pts(det.corners),
        "lines": [_line_full(l, det.scale) for l in det.lines],
        "sides": [_line_full(l, det.scale) for l in det.sides],
        "timings": {k: round(v * 1000, 1) for k, v in det.timings.items()},
        "detect_ms": _ms(t1),
    }
    return out


def scan(corners: list, mode: str = "bw", max_side: int = 1100, aspect: float | None = None):
    """Straighten and clean the current photo with the given corners (tl, tr, br, bl)."""
    rgb = _cache["photo"]
    h, w = rgb.shape[:2]
    c = D.order_corners(np.asarray(corners, float))
    t0 = time.perf_counter()
    size, asp, focal = P.output_size(c, (w, h), max_side, aspect)
    page, H = W.rectify(rgb, c, size)
    t1 = time.perf_counter()
    out = P.clean(page, mode)
    t2 = time.perf_counter()
    _cache["page"] = page
    _cache["output"] = out
    _cache["H"] = H
    _cache["corners"] = c
    return {
        "corners": _pts(c),
        "size": list(size),
        "aspect": round(asp, 5),
        "focal": round(focal, 1) if focal else None,
        "H": np.asarray(H).tolist(),
        "image": _encode(out),
        "warp_ms": round((t1 - t0) * 1000, 1),
        "clean_ms": round((t2 - t1) * 1000, 1),
    }


def reclean(mode: str):
    t0 = time.perf_counter()
    out = P.clean(_cache["page"], mode)
    _cache["output"] = out
    return {"image": _encode(out), "clean_ms": _ms(t0)}


def threshold(method: str = "sauvola", block: int = 31, param: float = 0.2, flatten: bool = True):
    """Black-and-white output of the current page with one method, for comparing them side by side."""
    t0 = time.perf_counter()
    gray = F.to_gray(_cache["page"])
    src = T.flatten(gray) if flatten else gray
    block = int(block) | 1
    if method == "mean":
        white = T.adaptive_mean(src, block, param)
    elif method == "gaussian":
        white = T.adaptive_gaussian(src, block, param)
    elif method == "otsu":
        white = src > T.otsu(src)
    else:
        white = T.sauvola(src, block, param, 128)
    out = np.where(white, 255.0, 0.0)
    return {"image": _encode(out), "ink": round(float((~white).mean()), 4), "ms": _ms(t0)}


def probe(x: float, y: float):
    """Where output pixel (x, y) comes from in the photo, and the bilinear weights of its four neighbours."""
    H = _cache["H"]
    rgb = _cache["photo"]
    sx, sy = Hm.apply(np.linalg.inv(H), np.array([[x, y]], float))[0]
    x0, y0 = math.floor(sx), math.floor(sy)
    fx, fy = sx - x0, sy - y0
    h, w = rgb.shape[:2]
    nbrs = []
    for dy, dx, wt in ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)), (1, 0, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = min(max(x0 + dx, 0), w - 1), min(max(y0 + dy, 0), h - 1)
        nbrs.append({"x": xi, "y": yi, "w": round(wt, 4), "rgb": np.round(rgb[yi, xi]).astype(int).tolist()})
    value = sum(np.array(n["rgb"], float) * n["w"] for n in nbrs)
    return {"src": [round(sx, 3), round(sy, 3)], "neighbours": nbrs, "value": np.round(value, 1).tolist()}


# --------------------------------------------------------------------------------------- pipeline stages


def _u8(img, lo=None, hi=None):
    a = np.asarray(img, float)
    lo = a.min() if lo is None else lo
    hi = a.max() if hi is None else hi
    return (a - lo) / max(hi - lo, 1e-9) * 255


def stages(sigma: float = 1.6, n_lines: int = 14):
    """Every intermediate picture of the corner search, on the shrunken photo."""
    det = _cache["detection"]
    gray = _cache["gray"]
    t0 = time.perf_counter()
    small = F.resize(gray, det.scale) if det.scale < 1 else gray
    blurred = F.gaussian_blur(small, sigma)
    gx, gy = F.sobel(blurred)
    mag = np.hypot(gx, gy)
    edges, _, _ = F.canny(small, sigma=sigma)
    acc, rhos, thetas = L.hough(edges, gx, gy)
    peaks = L.hough_peaks(acc, rhos, thetas, count=n_lines, rho_gap=6, theta_gap=3)
    quad, score, cand, sides = D.find_quad(small, n_lines=n_lines, sigma=sigma)
    t1 = time.perf_counter()
    # The accumulator, square-root scaled so faint sinusoids stay visible, rho along x.
    acc_img = np.sqrt(acc / max(acc.max(), 1)) * 255
    refine = []
    for pts, inl in det.inliers:
        if len(pts) > 600:
            keep = np.linspace(0, len(pts) - 1, 600).astype(int)
            pts, inl = pts[keep], inl[keep]
        refine.append({"pts": _pts(pts), "inliers": np.asarray(inl, bool).astype(int).tolist()})
    return {
        "scale": det.scale,
        "small": _encode(small),
        "blurred": _encode(blurred),
        "magnitude": _encode(_u8(np.sqrt(mag))),
        "edges": _encode(np.where(edges, 255.0, 0.0)),
        "edge_count": int(edges.sum()),
        "accumulator": _encode(acc_img),
        "rho_range": [float(rhos[0]), float(rhos[-1])],
        "peaks": [[r, t, v] for r, t, v in peaks],
        "quad": _pts(quad) if quad is not None else None,
        "sides": [list(s) for s in sides] if sides else [],
        "score": round(score, 3) if quad is not None else None,
        "refine": refine,
        "ms": round((t1 - t0) * 1000, 1),
    }


def dlt_info(corners: list, size: list):
    """The 8 x 9 DLT matrix for the current corners, its singular values with and without normalisation, and
    what happens at 12-megapixel scale if you solve through A^T A without normalising."""
    c = D.order_corners(np.asarray(corners, float))
    w, h = size
    dst = np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])
    A_raw = Hm.dlt_matrix(c, dst)
    T1, T2 = Hm.normalizer(c), Hm.normalizer(dst)
    A_norm = Hm.dlt_matrix(Hm.apply(T1, c), Hm.apply(T2, dst))
    sv_raw = np.linalg.svd(A_raw, compute_uv=False)
    sv_norm = np.linalg.svd(A_norm, compute_uv=False)
    H = Hm.dlt(c, dst)
    photo = _cache["photo"]
    ph, pw = photo.shape[:2]
    # The same page photographed at 4000 px across: scale everything up and compare solvers.
    k = 4000 / max(pw, ph)
    c_big, dst_big = (c + 0.5) * k - 0.5, (dst + 0.5) * k - 0.5
    H_true = Hm.dlt(c_big, dst_big)
    grid = c_big.mean(0) + (np.random.default_rng(0).uniform(-0.4, 0.4, (200, 2)) * np.ptp(c_big, 0))

    def err(Hx):
        return float(np.sqrt(((Hm.apply(Hx, grid) - Hm.apply(H_true, grid)) ** 2).sum(1).mean()))

    solvers = {
        "svd_norm": err(Hm.dlt(c_big, dst_big, True, "svd")),
        "svd_raw": err(Hm.dlt(c_big, dst_big, False, "svd")),
        "normal_norm": err(Hm.dlt(c_big, dst_big, True, "normal")),
        "normal_raw": err(Hm.dlt(c_big, dst_big, False, "normal")),
    }
    return {
        "A_raw": np.asarray(A_raw).tolist(),
        "A_norm": np.asarray(A_norm).tolist(),
        "sv_raw": sv_raw.tolist(),
        "sv_norm": sv_norm.tolist(),
        "cond_raw": float(sv_raw[0] / sv_raw[-2]),
        "cond_norm": float(sv_norm[0] / sv_norm[-2]),
        "H": np.asarray(H).tolist(),
        "residual": float(np.abs(Hm.apply(H, c) - dst).max()),
        "big_scale": round(k, 3),
        "solvers": solvers,
    }


# ------------------------------------------------------------------------------------------------- pdf


def add_page(label: str = ""):
    _cache["pages"].append((label, np.array(_cache["output"])))
    return {"pages": [p[0] for p in _cache["pages"]]}


def remove_page(index: int):
    if 0 <= index < len(_cache["pages"]):
        _cache["pages"].pop(index)
    return {"pages": [p[0] for p in _cache["pages"]]}


def make_pdf(dpi: float = 150.0):
    t0 = time.perf_counter()
    pages = [p[1] for p in _cache["pages"]]
    if not pages:
        return {"error": "no pages"}
    data = PDF.write_pdf(pages, dpi=dpi, title="Scanned pages")
    return {"pdf": base64.b64encode(data).decode("ascii"), "bytes": len(data), "ms": _ms(t0)}


# ------------------------------------------------------------------------------------------------ stitching


def stitch(a: dict, b: dict, work_side: int = 640):
    """Register photo b onto photo a and blend them."""
    t0 = time.perf_counter()
    A, B = _decode(a), _decode(b)
    ga, gb = F.to_gray(A), F.to_gray(B)
    s = min(1.0, work_side / max(ga.shape))
    sa = F.resize(ga, s) if s < 1 else ga
    sb = F.resize(gb, s) if s < 1 else gb
    t1 = time.perf_counter()
    pair = S.register(sa, sb)
    t2 = time.perf_counter()
    res = {
        "scale": s,
        "features": [len(pair.pts_a), len(pair.pts_b)],
        "matches_a": _pts(pair.pts_a[pair.matches[:, 0]]) if len(pair.matches) else [],
        "matches_b": _pts(pair.pts_b[pair.matches[:, 1]]) if len(pair.matches) else [],
        "inliers": np.asarray(pair.inliers, bool).astype(int).tolist(),
        "iterations": pair.iterations,
        "timings": {k: round(v * 1000, 1) for k, v in pair.timings.items()},
        "prep_ms": round((t1 - t0) * 1000, 1),
    }
    if pair.H is None:
        res["H"] = None
        return res
    Sm = np.array([[s, 0, 0.5 * s - 0.5], [0, s, 0.5 * s - 0.5], [0, 0, 1.0]])
    H_full = np.linalg.inv(Sm) @ pair.H @ Sm
    inl = pair.inliers
    err = Hm.symmetric_error(pair.H, pair.pts_b[pair.matches[inl, 1]], pair.pts_a[pair.matches[inl, 0]])
    try:
        canvas, offset = S.composite(A, B, H_full, fill=np.nan)
    except ValueError as e:
        res.update({"H": H_full.tolist(), "error": str(e)})
        return res
    t3 = time.perf_counter()
    # Keep the reply small: shrink the canvas for display.
    # Pixels neither photo covers become transparent. Shrink colour and coverage separately so the NaNs don't
    # bleed into the blur.
    covered = np.isfinite(canvas[..., 0]).astype(float)
    canvas = np.where(np.isfinite(canvas), canvas, 0.0)
    k = min(1.0, 1400 / max(canvas.shape[:2]))
    if k < 1:
        cov = F.resize(covered, k)
        shown = F.resize(canvas, k) / np.maximum(cov, 1e-6)[..., None]
    else:
        cov, shown = covered, canvas
    shown = np.concatenate([shown, (cov > 0.5)[..., None] * 255.0], -1)
    res.update(
        {
            "H": H_full.tolist(),
            "rms_px": round(float(np.sqrt((err**2).mean())) / s, 3),
            "image": _encode(shown),
            "offset": [int(offset[0]), int(offset[1])],
            "composite_ms": round((t3 - t2) * 1000, 1),
            "total_ms": _ms(t0),
        }
    )
    return res


def _clean(x):
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating,)):
        return _clean(float(x))
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def dispatch(fn: str, args_json: str):
    return json.dumps(_clean(globals()[fn](**json.loads(args_json or "{}"))), allow_nan=False)
