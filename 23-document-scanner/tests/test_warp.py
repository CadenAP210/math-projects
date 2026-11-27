import cv2
import numpy as np

from scanner import homography as Hm
from scanner import warp as W

RNG = np.random.default_rng(3)
IMG = cv2.GaussianBlur(RNG.uniform(0, 255, (120, 160)), (0, 0), 2.0)


def test_identity_and_integer_shift_are_exact():
    assert np.allclose(W.warp_perspective(IMG, np.eye(3), (160, 120)), IMG)
    T = np.array([[1, 0, 5], [0, 1, 3], [0, 0, 1.0]])
    out = W.warp_perspective(IMG, T, (160, 120))
    assert np.allclose(out[3:, 5:], IMG[:-3, :-5])


def test_bilinear_is_exact_on_planes():
    """Bilinear interpolation reproduces any function a + bx + cy + dxy exactly."""
    yy, xx = np.mgrid[0:30, 0:40].astype(float)
    f = lambda x, y: 3 + 2 * x - 0.5 * y + 0.1 * x * y
    x, y = RNG.uniform(0, 39, 200), RNG.uniform(0, 29, 200)
    assert np.allclose(W.bilinear(f(xx, yy), x, y), f(x, y))


def test_matches_opencv_warpPerspective():
    from tests.helpers import random_homography

    H = random_homography(RNG, (160, 120), 0.1)
    ours = W.warp_perspective(IMG, H, (160, 120))
    ref = cv2.warpPerspective(IMG, H, (160, 120), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    # Compare away from the border, where the two treat partly-outside samples differently. OpenCV rounds the
    # interpolation weights to 1/32 of a pixel, so agreement is close but not exact.
    inside = W.warp_perspective(np.ones_like(IMG), H, (160, 120)) == 1
    inside = cv2.erode(inside.astype(np.uint8), np.ones((5, 5))) > 0
    inside[:3] = inside[-3:] = False
    inside[:, :3] = inside[:, -3:] = False
    diff = np.abs(ours - ref)[inside]
    assert diff.mean() < 0.1 and diff.max() < 1.0


def test_rectify_inverts_a_known_photo():
    from tests.helpers import photo_of_page

    yy, xx = np.mgrid[0:297, 0:210]
    page = 128 + 90 * np.sin(xx / 9.0) * np.cos(yy / 11.0)  # smooth, so the lens blur barely changes it
    corners = np.array([[150, 60], [470, 90], [500, 420], [120, 400]], float)
    photo = photo_of_page(corners, page=page, clutter=False, noise=0)
    flat, _ = W.rectify(photo, corners, (210, 297))
    assert np.abs(flat[5:-5, 5:-5] - page[5:-5, 5:-5]).mean() < 2
