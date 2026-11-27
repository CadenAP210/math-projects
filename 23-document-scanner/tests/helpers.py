"""Synthetic test images with known geometry."""

import numpy as np

from scanner import homography as Hm
from scanner import warp as W


def text_page(h=297, w=210, seed=0):
    """A white page with rows of dark 'words' of random length, like a printed letter."""
    rng = np.random.default_rng(seed)
    page = np.full((h, w), 245.0)
    for y in range(20, h - 20, 9):
        x = 18
        while x < w - 30:
            n = int(rng.integers(6, 30))
            page[y : y + 4, x : min(x + n, w - 18)] = 40
            x += n + 5
    return page


def photo_of_page(corners, size=(640, 480), page=None, background=110.0, clutter=True, noise=2.0, seed=0):
    """Render `page` into a size[0] x size[1] photo with its corners at `corners` (tl, tr, br, bl), on a
    textured background, plus optional clutter (a dark bar and a lighter stripe crossing near the page)."""
    rng = np.random.default_rng(seed)
    page = text_page() if page is None else page
    h, w = page.shape
    W_, H_ = size
    yy, xx = np.mgrid[0:H_, 0:W_]
    photo = background + 15 * np.sin(xx / 37.0) * np.cos(yy / 53.0)
    if clutter:
        photo[int(0.1 * H_) : int(0.14 * H_), :] = 60  # a ruler-like bar across the top
        photo += 25 * (np.abs((xx - 0.85 * W_) * 0.6 - (yy - 0.5 * H_) * 0.8) < 6)  # diagonal stripe
    src = np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])
    Hpage = Hm.dlt(src, np.asarray(corners, float))
    warped = W.warp_perspective(page, Hpage, size, fill=np.nan)
    photo = np.where(np.isnan(warped), photo, warped)
    # Antialias the page border a little by blurring the composite, as a lens would.
    from scanner import filters as F

    photo = F.gaussian_blur(photo, 0.7)
    return np.clip(photo + rng.normal(0, noise, photo.shape), 0, 255)


def random_homography(rng, size=(640, 480), jitter=0.15):
    w, h = size
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    dst = src + rng.uniform(-jitter, jitter, (4, 2)) * [w, h]
    return Hm.dlt(src, dst)
