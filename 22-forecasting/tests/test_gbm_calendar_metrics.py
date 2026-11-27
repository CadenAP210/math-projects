import datetime as dt

import numpy as np
import pytest

from fcast import calendar as C
from fcast import gbm as G
from fcast import metrics as MT


def toy(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, (n, 6))
    noise = rng.standard_normal(n) * 0.5 * (1 + np.abs(X[:, 4]))
    return X, np.sin(2 * X[:, 0]) + X[:, 1] ** 2 + 0.5 * X[:, 2] * X[:, 3] + noise


def test_boosting_learns_and_matches_lightgbm_accuracy():
    X, y = toy(8000, 0)
    Xt, yt = toy(3000, 1)
    m = G.GBM(n_trees=200).fit(X, y)
    rmse = np.sqrt(np.mean((m.predict(Xt) - yt) ** 2))
    assert m.train_loss[-1] < m.train_loss[0]
    assert rmse < 1.15  # noise alone is about 1.06
    lgb = pytest.importorskip("lightgbm")
    ref = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, max_depth=6, num_leaves=64, min_child_samples=40,
                            subsample=0.8, subsample_freq=1, verbose=-1).fit(X, y)
    assert rmse < 1.03 * np.sqrt(np.mean((ref.predict(Xt) - yt) ** 2))


def test_quantile_boosting_coverage():
    X, y = toy(8000, 2)
    Xt, yt = toy(4000, 3)
    for tau in (0.1, 0.9):
        q = G.GBM(loss="quantile", tau=tau, n_trees=200).fit(X, y)
        assert abs(np.mean(yt < q.predict(Xt)) - tau) < 0.04


def test_local_time_matches_zoneinfo():
    zoneinfo = pytest.importorskip("zoneinfo")
    tz = zoneinfo.ZoneInfo("America/New_York")
    t = dt.datetime(2022, 1, 1, tzinfo=dt.timezone.utc)
    while t.year < 2027:
        assert C.to_local(t) == t.astimezone(tz).replace(tzinfo=None)
        t += dt.timedelta(hours=7)


def test_holidays():
    h = C.holidays(2026)
    assert h[dt.date(2026, 11, 26)] == "Thanksgiving"
    assert h[dt.date(2026, 7, 3)] == "Independence Day"  # 4 July 2026 is a Saturday
    assert dt.date(2026, 5, 25) in h


def test_interval_score_and_mase():
    a = np.array([1.0, 2.0, 3.0])
    assert MT.interval_score(a, a - 1, a + 1, 0.8) == pytest.approx(2.0)
    assert MT.interval_score(np.array([5.0]), np.array([0.0]), np.array([1.0]), 0.8) == pytest.approx(1 + 10 * 4)
    y = np.arange(48, dtype=float)
    assert MT.mase_scale(y, 24) == 24
