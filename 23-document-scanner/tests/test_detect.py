import numpy as np
import pytest

from scanner import detect as D
from tests.helpers import photo_of_page

CASES = [
    [[150, 60], [470, 90], [500, 420], [120, 400]],
    [[200, 40], [430, 70], [455, 450], [170, 430]],
    [[90, 130], [520, 80], [560, 330], [60, 400]],  # landscape-ish, strong perspective
]


@pytest.mark.parametrize("corners", CASES)
def test_finds_corners_to_a_pixel(corners):
    photo = photo_of_page(corners, seed=1)
    det = D.detect(photo)
    assert det.found
    assert np.linalg.norm(det.corners - np.array(corners, float), axis=1).max() < 1.0


def test_refinement_improves_on_the_coarse_search():
    corners = np.array(CASES[0], float)
    photo = photo_of_page(corners, size=(1600, 1200), seed=2)
    photo_corners = corners * 2.5 + 0.75
    photo = photo_of_page(photo_corners, size=(1600, 1200), seed=2)
    fine = D.detect(photo)
    coarse = D.detect(photo, refine_sides=False)
    e_f = np.linalg.norm(fine.corners - photo_corners, axis=1).max()
    e_c = np.linalg.norm(coarse.corners - photo_corners, axis=1).max()
    assert e_f < 1.0 and e_f < e_c


def test_dark_page_on_light_table():
    corners = CASES[1]
    from tests.helpers import text_page

    photo = photo_of_page(corners, page=255 - text_page(), background=220, clutter=False, seed=3)
    det = D.detect(photo)
    assert np.linalg.norm(det.corners - np.array(corners, float), axis=1).max() < 1.0


def test_no_page_falls_back_to_the_frame():
    photo = np.random.default_rng(0).normal(128, 3, (240, 320))
    det = D.detect(photo)
    assert not det.found and np.allclose(det.corners, [[0, 0], [319, 0], [319, 239], [0, 239]])


def test_order_corners():
    pts = np.array([[10, 90], [90, 10], [10, 10], [95, 85]], float)
    assert np.allclose(D.order_corners(pts), [[10, 10], [90, 10], [95, 85], [10, 90]])
