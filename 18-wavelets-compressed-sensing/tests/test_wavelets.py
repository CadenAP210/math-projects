import numpy as np
import pytest

from sparsity import compress, dwt, filters

NAMES = list(filters.WAVELETS)


@pytest.mark.parametrize("p", [1, 2, 3, 4, 5, 6])
def test_daubechies_filters_are_orthonormal_with_p_vanishing_moments(p):
    h = filters.daubechies(p)
    L = len(h)
    assert L == 2 * p
    assert h.sum() == pytest.approx(np.sqrt(2), abs=1e-12)
    for j in range(p):
        assert sum(h[k] * h[k + 2 * j] for k in range(L - 2 * j)) == pytest.approx(float(j == 0), abs=1e-12)
    g = filters.highpass(h)
    for j in range(p):  # the high-pass filter kills polynomials of degree below p
        assert abs(sum(g[k] * k**j for k in range(L))) < 1e-9 * max(1, L**j)


def test_d4_matches_closed_form():
    assert np.allclose(filters.daubechies(2), filters.d4_closed_form(), atol=1e-15)


@pytest.mark.parametrize("name", NAMES)
def test_1d_transform_is_orthogonal_matrix(name):
    W = dwt.matrix(64, filters.get(name))
    assert np.allclose(W @ W.T, np.eye(64), atol=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_perfect_reconstruction_and_energy_1d(name):
    h = filters.get(name)
    x = np.random.default_rng(0).normal(size=(4, 128))
    c = dwt.wavedec(x, h)
    assert np.allclose(dwt.waverec(c, h), x, atol=1e-12)
    assert np.allclose((c**2).sum(axis=1), (x**2).sum(axis=1))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("levels", [1, 3, None])
def test_perfect_reconstruction_and_energy_2d(name, levels, images):
    h = filters.get(name)
    img = images["dahlia64"]
    c = dwt.wavedec2(img, h, levels)
    assert np.allclose(dwt.waverec2(c, h, levels), img, atol=1e-12)
    assert (c**2).sum() == pytest.approx((img**2).sum(), rel=1e-12)


def test_rectangular_image_round_trips():
    h = filters.get("d4")
    img = np.random.default_rng(1).normal(size=(32, 64))
    assert np.allclose(dwt.waverec2(dwt.wavedec2(img, h), h), img)


def test_haar_coefficients_by_hand():
    # One Haar level of (4, 2, 5, 5): averages (6, 10)/√2, details (2, 0)/√2.
    a, d = dwt.analysis(np.array([4.0, 2.0, 5.0, 5.0]), filters.haar())
    assert np.allclose(a, np.array([6, 10]) / np.sqrt(2))
    assert np.allclose(d, np.array([2, 0]) / np.sqrt(2))


def test_wavelets_annihilate_polynomials_away_from_the_wrap():
    # D4 has two vanishing moments, so a straight line has zero finest-level details except where the periodic
    # extension wraps the end of the line back to its start.
    x = np.arange(64, dtype=float)
    _, d = dwt.analysis(x, filters.get("d4"))
    assert np.abs(d[:-1]).max() < 1e-12
    assert abs(d[-1]) > 1


def test_too_many_levels_is_rejected():
    with pytest.raises(ValueError):
        dwt.wavedec(np.zeros(16), filters.get("d8"), levels=3)


def test_subbands_tile_the_image():
    cover = np.zeros((64, 64), int)
    for b in dwt.subbands((64, 64), 4):
        (r0, r1), (c0, c1) = b["rows"], b["cols"]
        cover[r0:r1, c0:c1] += 1
    assert (cover == 1).all()


def test_keeping_largest_error_is_the_dropped_tail(images):
    img = images["pagoda64"]
    r = compress.compress(img, "d4", 0.1)
    dropped = r["coeffs"] - r["kept"]
    assert ((img - r["image"]) ** 2).sum() == pytest.approx((dropped**2).sum(), rel=1e-9)
    assert np.count_nonzero(r["kept"]) <= r["count"]


def test_psnr_curve_agrees_with_direct_compression(images):
    img = images["dahlia64"]
    fr = np.array([0.02, 0.1, 0.3])
    curve = compress.psnr_curve(img, "haar", fr)
    direct = [compress.compress(img, "haar", f)["psnr"] for f in fr]
    assert np.allclose(curve, direct, atol=1e-6)


def test_piecewise_constant_picture_is_exactly_sparse_in_haar(images):
    img = images["shapes256"]
    c = dwt.wavedec2(img, filters.haar())
    frac = np.mean(np.abs(c) > 1e-6)
    assert frac < 0.05
    assert compress.compress(img, "haar", frac)["psnr"] > 100


def test_natural_images_are_sparse_in_wavelets_not_pixels(images):
    for name in ("pagoda256", "dahlia256"):
        img = images[name]
        c = dwt.wavedec2(img, filters.get("d4"))
        assert compress.energy_in_largest(c - c.mean() * 0, 0.05) > 0.98
        assert compress.energy_in_largest(img - img.mean(), 0.05) < 0.25
