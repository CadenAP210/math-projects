import math

import cv2
import numpy as np

from scanner import filters as F
from scanner import lines as L

RNG = np.random.default_rng(5)


def _line_image(lines, shape=(200, 300)):
    img = np.zeros(shape, np.uint8)
    for rho, theta in lines:
        a, b = math.cos(theta), math.sin(theta)
        x0, y0 = a * rho, b * rho
        cv2.line(img, (int(x0 - 1000 * b), int(y0 + 1000 * a)), (int(x0 + 1000 * b), int(y0 - 1000 * a)), 255, 1)
    return img > 0


def test_hough_finds_drawn_lines():
    truth = [(80.0, math.radians(30)), (150.0, math.radians(100)), (-200.0, math.radians(170))]
    edges = _line_image(truth)
    acc, rhos, thetas = L.hough(edges)
    peaks = L.hough_peaks(acc, rhos, thetas, count=3)
    for rho, theta in truth:
        assert any(abs(r - rho) <= 1.5 and L.angle_between(t, theta) <= math.radians(1.01) for r, t, _ in peaks)


def test_hough_agrees_with_opencv():
    truth = [(120.0, math.radians(12)), (60.0, math.radians(95))]
    edges = _line_image(truth)
    acc, rhos, thetas = L.hough(edges)
    ours = L.hough_peaks(acc, rhos, thetas, count=2)
    ref = cv2.HoughLines(edges.astype(np.uint8) * 255, 1, math.pi / 180, 50)[:2, 0]
    for r, t in ref:
        assert any(abs(r - r2) <= 1.0 and L.angle_between(t, t2) <= math.radians(1.01) for r2, t2, _ in ours)


def test_accumulator_total_is_votes_times_thetas():
    edges = RNG.random((50, 60)) > 0.97
    acc, _, thetas = L.hough(edges)
    assert acc.sum() == edges.sum() * len(thetas)


def test_oriented_voting_finds_the_page_edge_only():
    img = np.zeros((120, 160))
    img[30:90, 40:120] = 200
    edges, gx, gy = F.canny(img, sigma=1.0)
    acc, rhos, thetas = L.hough(edges, gx, gy, window_deg=5)
    peaks = L.hough_peaks(acc, rhos, thetas, count=4)
    near = sorted(round(math.degrees(L.angle_between(t, 0.0))) for _, t, _ in peaks)
    assert near[:2] in ([0, 0], [0, 1], [1, 1]) and near[2:] == [90, 90]


def test_intersection():
    p = L.intersect((10.0, 0.0), (20.0, math.pi / 2))
    assert np.allclose(p, [10, 20])
    assert L.intersect((10.0, 0.3), (20.0, 0.3)) is None


def test_ransac_line_survives_half_outliers():
    t = RNG.uniform(0, 200, 100)
    true_theta, true_rho = math.radians(80), 50.0
    n = np.array([math.cos(true_theta), math.sin(true_theta)])
    d = np.array([-n[1], n[0]])
    pts = true_rho * n + t[:, None] * d + RNG.normal(0, 0.3, (100, 1)) * n
    junk = RNG.uniform(-100, 250, (100, 2))
    line, inl = L.fit_line_ransac(np.vstack([pts, junk]), threshold=1.5)
    assert abs(line[0] - true_rho) < 0.5 and L.angle_between(line[1], true_theta) < math.radians(0.3)
    assert inl[:100].mean() > 0.95
    # Plain least squares on the same points is dragged far off.
    bad = L.fit_line_tls(np.vstack([pts, junk]))
    assert L.angle_between(bad[1], true_theta) > math.radians(5)
