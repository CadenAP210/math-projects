import cv2
import numpy as np

from scanner import threshold as T

RNG = np.random.default_rng(11)


def _page():
    from tests.helpers import text_page

    yy, xx = np.mgrid[0:297, 0:210]
    light = 0.15 + 0.85 * (xx / 210)  # paper on the left is darker than ink on the right
    return np.clip(text_page() * light + RNG.normal(0, 3, (297, 210)), 0, 255)


def test_box_mean_matches_boxfilter():
    img = RNG.uniform(0, 255, (40, 50))
    ref = cv2.boxFilter(img, cv2.CV_64F, (7, 7), borderType=cv2.BORDER_REPLICATE)
    assert np.abs(T.box_mean(img, 7) - ref).max() < 1e-9


def test_adaptive_mean_equals_opencv_exactly():
    img = _page().astype(np.uint8)
    ref = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 7.5) > 0
    ours = T.adaptive_mean(img.astype(float), 15, 7.5, round_mean=True)
    assert np.array_equal(ours, ref)


def test_adaptive_gaussian_close_to_opencv():
    img = _page().astype(np.uint8)
    ref = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 7) > 0
    ours = T.adaptive_gaussian(img.astype(float), 15, 7)
    assert (ours == ref).mean() > 0.995


def test_otsu_equals_opencv():
    img = _page().astype(np.uint8)
    ref, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert T.otsu(img) == ref


def test_adaptive_beats_global_under_uneven_light():
    from tests.helpers import text_page

    truth = text_page() > 128  # True = paper
    img = _page()
    global_err = ((img > T.otsu(img)) != truth).mean()
    bw = T.scan_bw(img) > 128
    assert (bw != truth).mean() < 0.02 < global_err


def test_flatten_makes_paper_uniform():
    img = _page()
    flat = T.flatten(img)
    from tests.helpers import text_page

    p = text_page() > 128
    left, right = flat[:, 20:60][p[:, 20:60]], flat[:, -60:][p[:, -60:]]
    assert abs(left.mean() - right.mean()) < 6
    raw_left, raw_right = img[:, :60][p[:, :60]], img[:, -60:][p[:, -60:]]
    assert abs(raw_left.mean() - raw_right.mean()) > 60


def test_color_enhance_removes_a_cast():
    page = np.stack([_page() * 0.85, _page() * 0.8, _page() * 1.0], -1)
    out = T.enhance_color(np.clip(page, 0, 255))
    from tests.helpers import text_page

    paper = out[text_page() > 128]
    assert np.abs(paper.mean(0) - paper.mean()).max() < 3
