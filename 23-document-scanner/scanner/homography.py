"""Homographies: the direct linear transform, Hartley normalisation, RANSAC and the page's true aspect ratio.

A homography H is a 3x3 matrix, defined up to scale, acting on homogeneous points: (x', y', 1) ~ H (x, y, 1).
It is the most general map that sends straight lines to straight lines, which is why a photo of a flat page is
a homography of the page itself.
"""

from __future__ import annotations

import numpy as np


def apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, float)
    hom = np.c_[pts, np.ones(len(pts))] @ np.asarray(H, float).T
    return hom[:, :2] / hom[:, 2:3]


def normalizer(pts: np.ndarray) -> np.ndarray:
    """Hartley's similarity T: move the centroid to the origin and scale so the mean distance from it is sqrt 2.

    Without it, pixel coordinates near 1000 put entries of size 1, 1e3 and 1e6 side by side in the DLT matrix.
    Its smallest singular value then mixes noise from the huge entries into the tiny ones, and the answer
    depends on where the image origin happens to be.
    """
    pts = np.asarray(pts, float)
    c = pts.mean(0)
    d = np.sqrt(((pts - c) ** 2).sum(1)).mean()
    s = np.sqrt(2) / d if d > 0 else 1.0
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def dlt_matrix(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Two rows per correspondence. From x' ~ H x, the cross product x' x (H x) = 0 gives two independent
    linear equations in the nine entries of H:

        [ 0  0  0  -x -y -1   y'x  y'y  y' ] h = 0
        [ x  y  1   0  0  0  -x'x -x'y -x' ] h = 0
    """
    n = len(src)
    A = np.zeros((2 * n, 9))
    x, y = src[:, 0], src[:, 1]
    u, v = dst[:, 0], dst[:, 1]
    A[0::2, 3] = -x
    A[0::2, 4] = -y
    A[0::2, 5] = -1
    A[0::2, 6] = v * x
    A[0::2, 7] = v * y
    A[0::2, 8] = v
    A[1::2, 0] = x
    A[1::2, 1] = y
    A[1::2, 2] = 1
    A[1::2, 6] = -u * x
    A[1::2, 7] = -u * y
    A[1::2, 8] = -u
    return A


def dlt(src: np.ndarray, dst: np.ndarray, normalize: bool = True, solver: str = "svd") -> np.ndarray:
    """H with dst ~ H src, from four or more point pairs.

    The nine entries of H minimise |A h| subject to |h| = 1, so h is the right singular vector of A with the
    smallest singular value. With four pairs in general position A has rank 8 and the fit is exact; with more,
    it is a least-squares fit of the algebraic error.

    solver="normal" takes the same vector as the eigenvector of A^T A instead, a common shortcut. Forming
    A^T A squares A's condition number, about 4e9 for unnormalised pixel coordinates in a 12-megapixel photo,
    to about 1e19, past what double precision can hold. That is where skipping normalisation really breaks.
    """
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    if len(src) < 4:
        raise ValueError("a homography needs at least four point pairs")
    if normalize:
        T1, T2 = normalizer(src), normalizer(dst)
        s, d = apply(T1, src), apply(T2, dst)
    else:
        T1 = T2 = np.eye(3)
        s, d = src, dst
    A = dlt_matrix(s, d)
    if solver == "normal":
        _, vecs = np.linalg.eigh(A.T @ A)
        Hn = vecs[:, 0].reshape(3, 3)
    else:
        _, _, vt = np.linalg.svd(A)
        Hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(T2) @ Hn @ T1
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H / np.linalg.norm(H)


def reprojection_error(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Distance in pixels between where H sends each source point and where its partner actually is."""
    return np.sqrt(((apply(H, src) - np.asarray(dst, float)) ** 2).sum(1))


def symmetric_error(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Transfer error measured both ways, so a match is judged fairly in either image."""
    fwd = reprojection_error(H, src, dst)
    bwd = reprojection_error(np.linalg.inv(H), dst, src)
    return np.sqrt(0.5 * (fwd**2 + bwd**2))


def _degenerate(pts: np.ndarray) -> bool:
    """True if any three of the four points are (nearly) on a line, which makes the 4-point fit meaningless."""
    span2 = float(np.ptp(pts, 0).max()) ** 2
    for i in range(4):
        a, b, c = (pts[j] for j in range(4) if j != i)
        area = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        if area <= 1e-4 * span2:
            return True
    return False


def ransac(
    src: np.ndarray,
    dst: np.ndarray,
    threshold: float = 3.0,
    confidence: float = 0.999,
    max_iter: int = 5000,
    seed: int = 0,
) -> tuple[np.ndarray | None, np.ndarray, int]:
    """Robust homography from matches that include outliers.

    Repeatedly fit H to four random pairs and count the pairs it explains to within `threshold` pixels. If a
    fraction w of the matches is good, a sample is all-good with probability w^4, so after N samples the chance
    of never drawing one is (1 - w^4)^N. Setting that to 1 - confidence gives N = log(1 - p) / log(1 - w^4);
    N shrinks as better consensus sets show up. The winner is refit to all its inliers.

    Returns (H, inlier mask, iterations used).
    """
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    n = len(src)
    rng = np.random.default_rng(seed)
    best = np.zeros(n, bool)
    needed = max_iter
    it = 0
    while it < min(needed, max_iter):
        it += 1
        idx = rng.choice(n, 4, replace=False)
        if _degenerate(src[idx]) or _degenerate(dst[idx]):
            continue
        H = dlt(src[idx], dst[idx])
        if not np.all(np.isfinite(H)):
            continue
        with np.errstate(all="ignore"):
            err = symmetric_error(H, src, dst)
        inl = err < threshold
        if inl.sum() > best.sum():
            best = inl
            w = inl.mean()
            if w >= 1:
                needed = it
            else:
                needed = int(np.ceil(np.log(1 - confidence) / np.log(1 - w**4))) if w > 0 else max_iter
    if best.sum() < 4:
        return None, best, it
    H = dlt(src[best], dst[best])
    # One more round: the refit model may pick up inliers the 4-point sample missed.
    inl = symmetric_error(H, src, dst) < threshold
    if inl.sum() >= best.sum():
        best = inl
        H = dlt(src[best], dst[best])
    return H, best, it


def aspect_ratio(corners: np.ndarray, image_size: tuple[int, int]) -> tuple[float, float | None]:
    """True width / height of a photographed rectangle, and the camera's focal length in pixels.

    Let H0 map the unit square onto the photographed corners (tl, tr, br, bl). If the camera is a pinhole with
    focal length f and its principal point at the image centre, H0 = K [w r1, h r2, t] up to scale, with r1
    and r2 orthonormal. Writing h1, h2 for the first two columns of H0 (with the centre moved to the origin) and
    W = diag(1/f^2, 1/f^2, 1):

        h1^T W h2 = 0                          (r1 is perpendicular to r2), which gives f^2,
        w / h = sqrt(h1^T W h1 / h2^T W h2)    (|w r1| / |h r2|).

    When a pair of opposite sides is parallel in the photo, the first equation says nothing about f; then the
    ratio falls back to the mean lengths of opposite sides, which is exact for a straight-on photo.
    """
    c = np.asarray(corners, float)
    w_img, h_img = image_size
    centred = c - np.array([(w_img - 1) / 2, (h_img - 1) / 2])
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    H0 = dlt(unit, centred)
    h1, h2 = H0[:, 0], H0[:, 1]
    num = -(h1[0] * h2[0] + h1[1] * h2[1])
    den = h1[2] * h2[2]
    f = None
    if abs(den) > 1e-12 and num / den > 0:
        f2 = num / den
        f = float(np.sqrt(f2))
        # The estimate is only trustworthy when perspective is strong enough to pin it down.
        if not (0.2 * max(w_img, h_img) < f < 20 * max(w_img, h_img)):
            f = None
    if f is not None:
        Wm = np.diag([1 / f**2, 1 / f**2, 1.0])
        ratio = float(np.sqrt((h1 @ Wm @ h1) / (h2 @ Wm @ h2)))
        return ratio, f
    top = np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])
    len_ = np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])
    return float(top / len_), None
