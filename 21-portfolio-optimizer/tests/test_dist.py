import numpy as np
import pytest
from scipy import stats

from folio import dist


def test_normal_quantile_matches_scipy_to_full_precision():
    p = np.array([1e-300, 1e-12, 1e-4, 0.01, 0.025, 0.3, 0.7, 0.99, 1 - 1e-9])
    np.testing.assert_allclose(dist.norm_ppf(p), stats.norm.ppf(p), rtol=1e-14)
    assert dist.norm_ppf(0.5) == 0.0


def test_normal_cdf_and_pdf():
    x = np.linspace(-9, 9, 37)
    np.testing.assert_allclose(dist.norm_cdf(x), stats.norm.cdf(x), rtol=1e-13, atol=1e-300)
    np.testing.assert_allclose(dist.norm_pdf(x), stats.norm.pdf(x), rtol=1e-14)


@pytest.mark.parametrize("nu", [1.5, 2.2, 3.0, 4.5, 10.0, 60.0, 400.0])
def test_t_cdf_and_quantile(nu):
    x = np.linspace(-40, 40, 81)
    np.testing.assert_allclose(dist.t_cdf(x, nu), stats.t.cdf(x, nu), rtol=1e-12, atol=1e-15)
    p = np.array([1e-9, 1e-4, 0.01, 0.05, 0.3, 0.8, 0.99, 0.9999])
    np.testing.assert_allclose(dist.t_ppf(p, nu), stats.t.ppf(p, nu), rtol=1e-10)


@pytest.mark.parametrize("df", [1, 2, 3, 7])
def test_chi2_tail(df):
    for x in [1e-3, 0.5, 3.84, 12.0, 60.0, 300.0]:
        assert dist.chi2_sf(x, df) == pytest.approx(stats.chi2.sf(x, df), rel=1e-12, abs=1e-300)
