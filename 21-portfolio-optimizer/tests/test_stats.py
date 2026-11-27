import numpy as np
import pytest
from scipy import stats as ss

from folio import stats


def test_moments_and_jarque_bera_match_scipy():
    x = np.random.default_rng(0).standard_t(4, 3000)
    m = stats.moments(x)
    assert m.skew == pytest.approx(ss.skew(x), rel=1e-12)
    assert m.exkurt == pytest.approx(ss.kurtosis(x), rel=1e-12)
    jb = ss.jarque_bera(x)
    assert m.jb == pytest.approx(jb.statistic, rel=1e-12)
    assert m.jb_p == pytest.approx(jb.pvalue, rel=1e-9, abs=1e-300)


def test_tail_counts_on_normal_data_are_close_to_expected():
    x = np.random.default_rng(1).standard_normal(200_000)
    for row in stats.tail_counts(x, ks=(2, 3)):
        assert abs(row["seen"] - row["expected"]) < 4 * np.sqrt(row["expected"])


def test_t_fit_matches_scipy_mle():
    x = 0.01 * np.random.default_rng(2).standard_t(3.5, 4000) + 0.0004
    f = stats.fit_t(x)
    nu, loc, scale = ss.t.fit(x)
    assert f.nu == pytest.approx(nu, rel=1e-3)
    assert f.loc == pytest.approx(loc, abs=1e-6)
    assert f.scale == pytest.approx(scale, rel=1e-4)
    assert f.loglik >= ss.t.logpdf(x, nu, loc, scale).sum() - 1e-6


def test_t_fit_beats_normal_on_fat_tails_only():
    rng = np.random.default_rng(3)
    fat = rng.standard_t(3, 3000)
    assert stats.fit_t(fat).loglik - stats.normal_loglik(fat) > 100
    thin = rng.standard_normal(3000)
    assert stats.fit_t(thin).nu > 30


def test_qq_keeps_extremes():
    x = np.random.default_rng(4).standard_normal(5000)
    q = stats.qq(x, 50, nu=5.0)
    z = (x - x.mean()) / x.std(ddof=1)
    assert q["sample"][0] == pytest.approx(z.min())
    assert q["sample"][-1] == pytest.approx(z.max())
    assert len(q["t"]) == len(q["normal"])
