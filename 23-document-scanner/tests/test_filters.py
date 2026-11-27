import cv2
import numpy as np
import pytest

from scanner import filters as F

RNG = np.random.default_rng(1)
IMG = RNG.uniform(0, 255, (61, 83))


def test_correlate_matches_filter2d():
    k = RNG.normal(size=(5, 7))
    ours = F.correlate2d(IMG, k)
    ref = cv2.filter2D(IMG, cv2.CV_64F, k, borderType=cv2.BORDER_REFLECT_101)
    assert np.abs(ours - ref).max() < 1e-9


def test_convolve_flips_the_kernel():
    k = RNG.normal(size=(3, 5))
    ref = cv2.filter2D(IMG, cv2.CV_64F, k[::-1, ::-1].copy(), borderType=cv2.BORDER_REFLECT_101)
    assert np.abs(F.convolve2d(IMG, k) - ref).max() < 1e-9


def test_convolution_is_commutative_on_impulse():
    """Convolving an impulse returns the kernel itself, which is the defining property of convolution."""
    img = np.zeros((15, 15))
    img[7, 7] = 1
    k = RNG.normal(size=(3, 3))
    assert np.allclose(F.convolve2d(img, k, border="constant")[6:9, 6:9], k)


@pytest.mark.parametrize("border,cvb", [("replicate", cv2.BORDER_REPLICATE), ("constant", cv2.BORDER_CONSTANT)])
def test_other_borders(border, cvb):
    k = RNG.normal(size=(5, 5))
    ref = cv2.filter2D(IMG, cv2.CV_64F, k, borderType=cvb)
    assert np.abs(F.correlate2d(IMG, k, border) - ref).max() < 1e-9


@pytest.mark.parametrize("sigma", [0.8, 1.5, 3.0])
def test_gaussian_matches_opencv(sigma):
    ksize = int(round(sigma * 8 + 1)) | 1
    assert np.allclose(F.gaussian_kernel(sigma).ravel(), cv2.getGaussianKernel(ksize, sigma).ravel(), atol=1e-12)
    ref = cv2.GaussianBlur(IMG, (0, 0), sigma)
    assert np.abs(F.gaussian_blur(IMG, sigma) - ref).max() < 1e-9


def test_separable_equals_full_2d():
    g = F.gaussian_kernel(1.2)
    assert np.allclose(F.separable(IMG, g, g), F.correlate2d(IMG, np.outer(g, g)), atol=1e-9)


def test_sobel_matches_opencv():
    gx, gy = F.sobel(IMG)
    assert np.abs(gx - cv2.Sobel(IMG, cv2.CV_64F, 1, 0, ksize=3)).max() < 1e-9
    assert np.abs(gy - cv2.Sobel(IMG, cv2.CV_64F, 0, 1, ksize=3)).max() < 1e-9


def test_sobel_on_a_ramp_is_eight_times_the_slope():
    yy, xx = np.mgrid[0:20, 0:20]
    gx, gy = F.sobel(3.0 * xx - 2.0 * yy)
    assert np.allclose(gx[2:-2, 2:-2], 24.0) and np.allclose(gy[2:-2, 2:-2], -16.0)


def test_upscale_matches_cv2_resize():
    small = RNG.uniform(0, 255, (20, 30))
    ref = cv2.resize(small, (60, 40), interpolation=cv2.INTER_LINEAR)
    assert np.abs(F.resize(small, 2.0) - ref).max() < 1e-9


def test_canny_agrees_with_opencv():
    from tests.helpers import photo_of_page

    img = photo_of_page([[150, 60], [470, 90], [500, 420], [120, 400]], clutter=False, noise=0)
    ours, _, _ = F.canny(img, sigma=0, low=60, high=150)
    ref = cv2.Canny(np.clip(img, 0, 255).astype(np.uint8), 60, 150, L2gradient=True) > 0
    # Rounding of the image to 8 bits and tie-breaking in thinning differ slightly; edges match to within a
    # pixel almost everywhere.
    near_ref = F._dilate8(ref)
    near_ours = F._dilate8(ours)
    precision = (ours & near_ref).sum() / ours.sum()
    recall = (ref & near_ours).sum() / ref.sum()
    assert precision > 0.95 and recall > 0.95


def test_canny_thins_to_one_pixel():
    img = np.zeros((40, 40))
    img[:, 20:] = 200
    edges, _, _ = F.canny(img, sigma=1.0)
    rows = edges[5:-5].sum(1)
    assert np.all(rows == 1)
