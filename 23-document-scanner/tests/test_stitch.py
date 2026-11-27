import numpy as np

from scanner import filters as F
from scanner import homography as Hm
from scanner import stitch as S
from scanner import warp as W


def _scene(seed=0):
    rng = np.random.default_rng(seed)
    img = F.gaussian_blur(rng.uniform(0, 255, (300, 400)), 2.0)
    return (img - img.min()) / np.ptp(img) * 255


def test_register_recovers_a_known_homography():
    a = _scene()
    H = np.array([[0.95, 0.05, 40.0], [-0.04, 0.97, 15.0], [1e-5, -2e-5, 1.0]])
    b = W.warp_perspective(a, np.linalg.inv(H), (400, 300))  # b(p) = a(H p), so H maps b's pixels into a
    pair = S.register(a, b, count=300)
    assert pair.H is not None and pair.inliers.sum() > 30
    grid = np.array([[100, 100], [300, 100], [300, 200], [100, 200]], float)
    assert np.abs(Hm.apply(pair.H, grid) - Hm.apply(H, grid)).max() < 1.0


def test_composite_puts_both_images_on_one_canvas():
    a = _scene(1)
    b = a[:, 100:]
    T = np.array([[1, 0, 100.0], [0, 1, 0], [0, 0, 1]])
    canvas, offset = S.composite(a, b, T)
    assert canvas.shape == a.shape and offset == (0, 0)
    assert np.abs(canvas[5:-5, 5:-5] - a[5:-5, 5:-5]).max() < 1e-6


def test_harris_fires_on_corners_not_edges():
    img = np.zeros((60, 60))
    img[20:, 20:] = 255
    r = S.Fe.harris(img)
    y, x = np.unravel_index(np.argmax(r), r.shape)
    assert abs(x - 20) <= 2 and abs(y - 20) <= 2
    assert r[40, 20] < 0.05 * r.max()  # on the straight edge
