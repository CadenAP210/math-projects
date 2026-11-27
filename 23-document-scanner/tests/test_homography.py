import cv2
import numpy as np

from scanner import homography as Hm

RNG = np.random.default_rng(7)


def test_four_points_match_getPerspectiveTransform():
    src = np.array([[10, 20], [600, 35], [580, 470], [30, 430]], float)
    dst = np.array([[0, 0], [400, 0], [400, 560], [0, 560]], float)
    ref = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    ours = Hm.dlt(src, dst)
    assert np.allclose(Hm.apply(ours, src), dst, atol=1e-8)
    assert np.allclose(ours, ref, atol=1e-5 * np.abs(ref).max())


def test_dlt_recovers_exact_homography_from_many_points():
    from tests.helpers import random_homography

    H = random_homography(RNG)
    src = RNG.uniform(0, 640, (30, 2))
    H2 = Hm.dlt(src, Hm.apply(H, src))
    assert np.allclose(H2, H / H[2, 2], atol=1e-9)


def test_least_squares_fit_is_as_good_as_opencv():
    from tests.helpers import random_homography

    H = random_homography(RNG)
    src = RNG.uniform(0, 640, (60, 2))
    dst = Hm.apply(H, src) + RNG.normal(0, 1.0, (60, 2))
    ours = np.sqrt((Hm.reprojection_error(Hm.dlt(src, dst), src, dst) ** 2).mean())
    ref_H, _ = cv2.findHomography(src, dst, 0)  # DLT plus Levenberg-Marquardt refinement
    ref = np.sqrt((Hm.reprojection_error(ref_H, src, dst) ** 2).mean())
    assert ours < 1.02 * ref


def _big_photo_case(seed):
    rng = np.random.default_rng(seed)
    W, H_ = 4000, 3000  # a 12-megapixel photo
    corners = np.array([[0, 0], [W, 0], [W, H_], [0, H_]], float)
    H = Hm.dlt(corners, corners + rng.uniform(-0.15, 0.15, (4, 2)) * [W, H_])
    src = rng.uniform(0, 1, (4, 2)) * [W, H_]
    test = rng.uniform(0, 1, (300, 2)) * [W, H_]
    return H, src, Hm.apply(H, src), test


def _err(H_est, H, test):
    return np.sqrt(((Hm.apply(H_est, test) - Hm.apply(H, test)) ** 2).sum(1).mean())


def test_normalization_matters_with_normal_equations():
    """Hartley's pitfall, measured: through A^T A, unnormalised pixel coordinates lose the homography."""
    raw, norm = [], []
    for seed in range(40):
        H, src, dst, test = _big_photo_case(seed)
        raw.append(_err(Hm.dlt(src, dst, normalize=False, solver="normal"), H, test))
        norm.append(_err(Hm.dlt(src, dst, normalize=True, solver="normal"), H, test))
    assert np.median(raw) > 1.0  # pixels
    assert np.max(norm) < 1e-5


def test_svd_survives_without_normalization():
    """Working on A directly (SVD) keeps the error tiny even unnormalised; the conditioning is still awful."""
    for seed in range(40):
        H, src, dst, test = _big_photo_case(seed)
        assert _err(Hm.dlt(src, dst, normalize=False), H, test) < 0.05
    cond_raw = np.linalg.cond(Hm.dlt_matrix(src, dst))
    T1, T2 = Hm.normalizer(src), Hm.normalizer(dst)
    cond_norm = np.linalg.cond(Hm.dlt_matrix(Hm.apply(T1, src), Hm.apply(T2, dst)))
    assert cond_raw > 1e4 * cond_norm


def test_normalizer_properties():
    pts = RNG.uniform(100, 900, (50, 2))
    q = Hm.apply(Hm.normalizer(pts), pts)
    assert np.allclose(q.mean(0), 0, atol=1e-12)
    assert np.isclose(np.sqrt((q**2).sum(1)).mean(), np.sqrt(2))


def test_ransac_ignores_outliers():
    from tests.helpers import random_homography

    H = random_homography(RNG)
    src = RNG.uniform(0, 640, (100, 2))
    dst = Hm.apply(H, src) + RNG.normal(0, 0.5, (100, 2))
    bad = RNG.random(100) < 0.45
    dst[bad] = RNG.uniform(0, 640, (bad.sum(), 2))
    H2, inl, it = Hm.ransac(src, dst, threshold=3.0)
    assert inl[~bad].mean() > 0.95 and inl[bad].mean() < 0.05
    grid = RNG.uniform(0, 640, (50, 2))
    assert np.abs(Hm.apply(H2, grid) - Hm.apply(H, grid)).max() < 1.5
    # Adaptive stopping: with 55% inliers, 99.9% confidence needs about 74 samples, far below the cap.
    assert it < 400


def test_aspect_ratio_from_a_synthetic_camera():
    """Photograph a 3:2 rectangle with a pinhole camera (focal 900 px) at an angle; recover both numbers."""
    f, w_img, h_img = 900.0, 1280, 960
    K = np.array([[f, 0, (w_img - 1) / 2], [0, f, (h_img - 1) / 2], [0, 0, 1]])
    a, b = np.radians(25), np.radians(-15)
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    R = Ry @ Rx
    rect = np.array([[-1.5, -1, 0], [1.5, -1, 0], [1.5, 1, 0], [-1.5, 1, 0]])
    cam = rect @ R.T + [0.2, -0.1, 6.0]
    img = cam @ K.T
    corners = img[:, :2] / img[:, 2:]
    ratio, focal = Hm.aspect_ratio(corners, (w_img, h_img))
    assert abs(ratio - 1.5) < 1e-6 and abs(focal - f) < 1e-4


def test_aspect_ratio_straight_on():
    ratio, focal = Hm.aspect_ratio(np.array([[100, 100], [310, 100], [310, 397], [100, 397]]), (640, 480))
    assert focal is None and abs(ratio - 210 / 297) < 1e-9
