"""Find and read a QR code in a photograph.

1. Threshold each pixel against the mean brightness of its neighbourhood, so shadows and uneven light
   don't matter (an integral image makes every local mean O(1)).
2. Scan rows for the finder pattern's signature: dark, light, dark, light, dark runs in the ratio
   1 : 1 : 3 : 1 : 1, the same along any line through the centre. Confirm each hit down the column.
3. The three finders form a right angle; the corner is the top left, and the sign of a cross product says
   which of the others is top right, so a code reads at any rotation.
4. Their spacing in modules gives the version. A fourth reference point, the alignment pattern found by
   template matching (or the parallelogram's corner for version 1), fixes a perspective transform
   (homography) from module coordinates to pixels.
5. Sample every module centre. Modules whose brightness sits close to the threshold are flagged as unsure,
   and the Reed–Solomon decoder treats the codewords they belong to as erasures.

All of the per-pixel work is vectorised with NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from . import qr


class NotFound(ValueError):
    pass


def to_gray(rgba: np.ndarray) -> np.ndarray:
    if rgba.ndim == 2:
        return rgba.astype(np.float32)
    return (0.299 * rgba[..., 0] + 0.587 * rgba[..., 1] + 0.114 * rgba[..., 2]).astype(np.float32)


def local_threshold(gray: np.ndarray, window: int | None = None) -> np.ndarray:
    """Per-pixel threshold: the mean of a square neighbourhood, from an integral image."""
    h, w = gray.shape
    window = window or max(15, (min(h, w) // 8) | 1)
    r = window // 2
    ii = np.pad(gray, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    y0 = np.clip(np.arange(h) - r, 0, h)
    y1 = np.clip(np.arange(h) + r + 1, 0, h)
    x0 = np.clip(np.arange(w) - r, 0, w)
    x1 = np.clip(np.arange(w) + r + 1, 0, w)
    area = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    total = ii[y1][:, x1] - ii[y0][:, x1] - ii[y1][:, x0] + ii[y0][:, x0]
    mean = total / area
    # A little below the mean, so flat light areas don't flicker; never above the global midpoint of
    # a high-contrast patch.
    return mean - 0.04 * (gray.max() - gray.min())


def _runs(line: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run-length encode a boolean line: (starts, lengths, values)."""
    change = np.flatnonzero(np.diff(line.astype(np.int8))) + 1
    starts = np.concatenate(([0], change))
    lengths = np.diff(np.concatenate((starts, [len(line)])))
    return starts, lengths, line[starts]


def _ratio_ok(runs: np.ndarray) -> bool:
    total = runs.sum()
    if total < 7:
        return False
    unit = total / 7.0
    tol = unit * 0.55
    return (abs(runs[0] - unit) < tol and abs(runs[1] - unit) < tol and abs(runs[2] - 3 * unit) < 3 * tol
            and abs(runs[3] - unit) < tol and abs(runs[4] - unit) < tol)


def _scan_line(line: np.ndarray):
    """Centres and widths of 1:1:3:1:1 patterns along one line."""
    starts, lengths, values = _runs(line)
    out = []
    for i in range(len(lengths) - 4):
        if values[i] and _ratio_ok(lengths[i:i + 5]):
            out.append((starts[i + 2] + lengths[i + 2] / 2.0, lengths[i:i + 5].sum()))
    return out


def _vertical_check(dark: np.ndarray, cx: float, cy: float, width: float):
    """Confirm a candidate down its column; return the refined centre y and the vertical extent."""
    x = int(round(cx))
    h = dark.shape[0]
    span = int(width)
    y0, y1 = max(0, int(cy) - span), min(h, int(cy) + span + 1)
    col = dark[y0:y1, x]
    for c, w in _scan_line(col):
        y = y0 + c
        if abs(y - cy) < width / 7 * 1.5 and abs(w - width) < width * 0.5:
            return y, w
    return None


@dataclass
class Finder:
    x: float
    y: float
    module: float
    votes: int


def find_finders(dark: np.ndarray) -> list[Finder]:
    h, w = dark.shape
    step = max(1, h // 300)
    hits = []
    for y in range(0, h, step):
        for cx, width in _scan_line(dark[y]):
            v = _vertical_check(dark, cx, y, width)
            if v is None:
                continue
            cy, height = v
            # Re-centre horizontally along the refined row.
            row = dark[int(round(cy))]
            x0 = max(0, int(cx - width))
            again = [(x0 + c, wd) for c, wd in _scan_line(row[x0:int(cx + width) + 1]) if abs(x0 + c - cx) < width / 4]
            if again:
                cx, width = again[0]
            hits.append((cx, cy, (width + height) / 14.0))
    # Cluster hits that belong to the same finder.
    clusters: list[list[tuple[float, float, float]]] = []
    for x, y, m in hits:
        for cl in clusters:
            cx = np.mean([p[0] for p in cl])
            cy = np.mean([p[1] for p in cl])
            if abs(cx - x) < 3 * m and abs(cy - y) < 3 * m:
                cl.append((x, y, m))
                break
        else:
            clusters.append([(x, y, m)])
    finders = [Finder(float(np.mean([p[0] for p in c])), float(np.mean([p[1] for p in c])),
                      float(np.mean([p[2] for p in c])), len(c)) for c in clusters]
    return sorted(finders, key=lambda f: -f.votes)


def _orient(three: list[Finder]) -> tuple[Finder, Finder, Finder] | None:
    """Assign top-left, top-right and bottom-left, or None if they aren't a plausible right angle."""
    best = None
    for i in range(3):
        tl = three[i]
        a, b = [three[j] for j in range(3) if j != i]
        va = np.array([a.x - tl.x, a.y - tl.y])
        vb = np.array([b.x - tl.x, b.y - tl.y])
        la, lb = np.linalg.norm(va), np.linalg.norm(vb)
        if la == 0 or lb == 0:
            continue
        cos = abs(va @ vb) / (la * lb)
        score = cos + abs(la - lb) / max(la, lb)
        if best is None or score < best[0]:
            cross = va[0] * vb[1] - va[1] * vb[0]
            tr, bl = (a, b) if cross > 0 else (b, a)
            best = (score, tl, tr, bl)
    if best is None or best[0] > 0.5:
        return None
    return best[1], best[2], best[3]


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The 3×3 projective map sending four src points to four dst points (direct linear transform)."""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b.extend([u, v])
    h = np.linalg.solve(np.array(A, float), np.array(b, float))
    return np.append(h, 1.0).reshape(3, 3)


def apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def _sample(gray: np.ndarray, thresh: np.ndarray, pts: np.ndarray):
    h, w = gray.shape
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return gray[yi, xi], thresh[yi, xi]


def homographies(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Many homographies at once: one fixed set of four src points, a batch (B, 4, 2) of dst quads."""
    B = len(dst)
    A = np.zeros((B, 8, 8))
    x, y = src[:, 0], src[:, 1]
    u, v = dst[..., 0], dst[..., 1]
    A[:, 0::2, 0] = x
    A[:, 0::2, 1] = y
    A[:, 0::2, 2] = 1
    A[:, 1::2, 3] = x
    A[:, 1::2, 4] = y
    A[:, 1::2, 5] = 1
    A[:, 0::2, 6] = -u * x
    A[:, 0::2, 7] = -u * y
    A[:, 1::2, 6] = -v * x
    A[:, 1::2, 7] = -v * y
    b = np.stack([u, v], -1).reshape(B, 8)
    h = np.linalg.solve(A, b[..., None])[..., 0]
    return np.concatenate([h, np.ones((B, 1))], 1).reshape(B, 3, 3)


_PATTERNS: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def known_modules(version: int) -> tuple[np.ndarray, np.ndarray]:
    """Module centres whose colour is fixed for every symbol of this version, and that colour: finders,
    separators, timing lines, alignment patterns, version information, and the light quiet-zone ring.
    Only the format bits, which depend on the level and mask, are left out."""
    if version not in _PATTERNS:
        a, b = qr.Grid(version), qr.Grid(version)
        a.draw_format(0)
        b.draw_format(0x7FFF)
        n = a.size
        fmt = np.array(a.dark) != np.array(b.dark)
        fixed = np.array(a.fixed) & ~fmt
        # The three finders and their separators are pinned by the finder centres already, so they say
        # nothing about the perspective; leaving them out makes the score sensitive to what does.
        fixed[:8, :8] = fixed[:8, n - 8:] = fixed[n - 8:, :8] = False
        rr, cc = np.nonzero(fixed)
        pts = [np.c_[cc, rr]]
        dark = [np.array(a.dark)[rr, cc]]
        ring = [(i, -1) for i in range(-1, n + 1)] + [(i, n) for i in range(-1, n + 1)]
        ring += [(-1, i) for i in range(n)] + [(n, i) for i in range(n)]
        pts.append(np.array(ring))
        dark.append(np.zeros(len(ring), bool))
        _PATTERNS[version] = (np.vstack(pts).astype(float) + 0.5, np.concatenate(dark))
    return _PATTERNS[version]


def _fit_fourth_corner(gray, thresh, contrast, version, src3, dst3):
    """The perspective map through the three finders that best reproduces the symbol's fixed patterns.

    Three finder centres leave the map's two perspective parameters free; they're pinned by a fourth
    point, the bottom-right "virtual finder" centre. Searching for it coarse to fine, scoring each map by
    the fraction of known modules it gets right, uses every alignment pattern and both timing lines at
    once, and the winning score says how plausible this reading is at all.
    """
    size = qr.size_of(version)
    pts, expected = known_modules(version)
    src = np.vstack([src3, [[size - 3.5, size - 3.5]]])
    u = (dst3[1] - dst3[0]) / (size - 7)
    w = (dst3[2] - dst3[0]) / (size - 7)
    guess = dst3[1] + dst3[2] - dst3[0]
    h_img, w_img = gray.shape
    # Every module centre in the bottom-right quarter, where the fourth corner has its effect. When the
    # map is right these samples sit mid-module, far from the threshold; when it's off they straddle
    # edges. That sharpness breaks ties the fixed patterns leave open, as on version 1, which has no
    # alignment pattern at all.
    rr, cc = np.mgrid[size // 2:size, size // 2:size]
    probe = np.c_[cc.ravel(), rr.ravel()] + 0.5
    probe = probe[:: max(1, len(probe) // 160)]
    allpts = np.vstack([pts, probe])
    px, py = allpts[:, 0], allpts[:, 1]
    known = len(pts)

    def score(cand):
        corner = guess + cand[:, :1] * u + cand[:, 1:] * w
        dst = np.concatenate([np.broadcast_to(dst3, (len(cand), 3, 2)), corner[:, None, :]], 1)
        H = homographies(src, dst)[:, :, :, None]
        X = H[:, 0, 0] * px + H[:, 0, 1] * py + H[:, 0, 2]
        Y = H[:, 1, 0] * px + H[:, 1, 1] * py + H[:, 1, 2]
        Z = H[:, 2, 0] * px + H[:, 2, 1] * py + H[:, 2, 2]
        ok = (Z > 1e-9).all(1)  # a map that folds the symbol through infinity is no map
        Z = np.where(Z > 1e-9, Z, 1.0)
        xi = np.clip(np.rint(X / Z), 0, w_img - 1).astype(np.intp)
        yi = np.clip(np.rint(Y / Z), 0, h_img - 1).astype(np.intp)
        g, t = gray[yi, xi], thresh[yi, xi]
        fit = ((g[:, :known] < t[:, :known]) == expected).mean(1)
        sharp = np.minimum(np.abs(g[:, known:] - t[:, known:]) / (0.5 * contrast), 1.0).mean(1)
        return np.where(ok, fit + 0.1 * sharp, 0.0)

    def grid(centre, reach, step):
        offs = np.arange(-reach, reach + 1e-9, step)
        a, b = np.meshgrid(offs, offs)
        return centre + np.c_[a.ravel(), b.ravel()]

    # The score has false peaks (alignment patterns and timing lines repeat), so refine several basins.
    # A steep viewing angle can move the corner a third of the symbol away from the parallelogram guess.
    coarse = grid(np.zeros(2), float(np.ceil(0.32 * size / 2) * 2), 2.0)
    sc = score(coarse)
    best, best_score = np.zeros(2), -1.0
    for start in coarse[np.argsort(-sc)[:6]]:
        here = start
        for reach, step in ((2.0, 0.5), (0.5, 0.125)):
            cand = grid(here, reach, step)
            s_ = score(cand)
            i = int(s_.argmax())
            here, here_score = cand[i], float(s_[i])
        if here_score > best_score:
            best, best_score = here, here_score
    corner = guess + best[0] * u + best[1] * w
    return homography(src, np.vstack([dst3, corner])), min(1.0, best_score / 1.1)


@dataclass
class Located:
    modules: list[list[bool]]
    unsure: list[list[bool]]
    corners: list[list[float]]  # the symbol's outline in pixels: TL, TR, BR, BL
    finders: list[list[float]]
    version: int
    fit: float = 0.0  # fraction of the fixed modules the perspective map reproduces


def _grid(gray, thresh, H, size, contrast):
    rr, cc = np.mgrid[0:size, 0:size]
    g, t = _sample(gray, thresh, apply(H, np.c_[cc.ravel() + 0.5, rr.ravel() + 0.5]))
    return (g < t).reshape(size, size), (np.abs(g - t) < 0.08 * contrast).reshape(size, size)


def locate(gray: np.ndarray, version_hint: int | None = None, limit: int = 6) -> list[Located]:
    """Candidate module grids for the code in the image, most plausible first.

    Every right-angled trio of finder candidates and every nearby version is tried. Each gets the
    perspective map that best reproduces the symbol's fixed patterns, and the candidates are ranked by
    that fit: the wrong version or the wrong trio can't line the patterns up.
    """
    thresh = local_threshold(gray)
    finders = find_finders(gray < thresh)[:6]
    if len(finders) < 3:
        raise NotFound(f"found {len(finders)} finder pattern{'s' if len(finders) != 1 else ''}, need 3")
    contrast = max(1.0, float(np.percentile(gray, 95) - np.percentile(gray, 5)))
    trios = sorted(combinations(finders, 3), key=lambda t: -sum(f.votes for f in t))
    scored = []
    for trio in trios:
        o = _orient(list(trio))
        if o is None:
            continue
        tl, tr, bl = o
        # Row and column scans cross a finder rotated by θ at width w / cos θ, so undo that stretch.
        theta = np.arctan2(tr.y - tl.y, tr.x - tl.x)
        module = (tl.module + tr.module + bl.module) / 3 * max(abs(np.cos(theta)), abs(np.sin(theta)))
        d = (np.hypot(tr.x - tl.x, tr.y - tl.y) + np.hypot(bl.x - tl.x, bl.y - tl.y)) / 2
        estimate = (d / module + 7 - 17) / 4
        near = [version_hint] if version_hint else range(max(1, round(estimate) - 2),
                                                          min(qr.MAX_VERSION, round(estimate) + 2) + 1)
        dst = np.array([[tl.x, tl.y], [tr.x, tr.y], [bl.x, bl.y]])
        for v in near:
            size = qr.size_of(v)
            src = np.array([[3.5, 3.5], [size - 3.5, 3.5], [3.5, size - 3.5]])
            H, score = _fit_fourth_corner(gray, thresh, contrast, v, src, dst)
            scored.append((score, v, H, [[tl.x, tl.y], [tr.x, tr.y], [bl.x, bl.y]]))
        if max(c[0] for c in scored) > 0.95:
            break  # trios come most-voted first; this one is clearly the code
    if not scored:
        raise NotFound("found finder-like shapes, but no three of them form a QR code's corner")
    scored.sort(key=lambda c: -c[0])
    out = []
    for score, v, H, fs in scored[:limit]:
        size = qr.size_of(v)
        mods, unsure = _grid(gray, thresh, H, size, contrast)
        corners = apply(H, np.array([[0, 0], [size, 0], [size, size], [0, size]], float))
        out.append(Located(mods.tolist(), unsure.tolist(), corners.tolist(), fs, v, score))
    return out


def read(gray: np.ndarray) -> tuple[qr.Reading, Located]:
    """Locate and decode; tries each candidate grid, and its mirror image, until one decodes."""
    last = None
    for loc in locate(gray):
        for mirror in (False, True):
            mods, uns = loc.modules, loc.unsure
            if mirror:
                mods = [list(r) for r in zip(*mods)]
                uns = [list(r) for r in zip(*uns)]
            try:
                return qr.decode_modules(mods, uns), loc
            except (qr.QRError, ValueError) as err:
                last = err
    raise NotFound(f"located a code but couldn't decode it: {last}")
