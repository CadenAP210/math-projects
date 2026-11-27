import math

import numpy as np
import pytest

from folio import sharpe as SH


def test_lo_and_mertens_agree_for_normal_returns():
    x = np.random.default_rng(0).normal(0.0004, 0.01, 20000)
    sr = SH.sharpe(x)
    assert SH.se_mertens(x) == pytest.approx(SH.se_lo(sr, len(x)), rel=0.02)


def test_lo_standard_error_covers_in_simulation():
    rng = np.random.default_rng(1)
    T, true = 1260, 0.8
    hits = 0
    for _ in range(300):
        x = rng.normal(true / math.sqrt(252) * 0.01, 0.01, T)
        s = SH.sharpe(x)
        hits += abs(s - true) < 1.96 * SH.se_lo(s, T)
    assert 0.91 < hits / 300 < 0.98


def test_stationary_bootstrap_indices():
    rng = np.random.default_rng(2)
    idx = SH.stationary_indices(1000, 200, 10.0, rng)
    assert idx.shape == (200, 1000) and idx.min() >= 0 and idx.max() < 1000
    cont = (np.diff(idx, axis=1) % 1000) == 1
    # a block continues with probability 1 − 1/b (plus the rare random jump to the next index)
    assert cont.mean() == pytest.approx(0.9, abs=0.01)
    counts = np.bincount(idx.ravel(), minlength=1000)
    assert counts.std() / counts.mean() < 0.15


def test_bootstrap_interval_brackets_estimate():
    x = np.random.default_rng(3).normal(0.0003, 0.01, 3000)
    iv, srs = SH.bootstrap(x, 1000)
    assert iv.low < iv.estimate < iv.high
    assert iv.se == pytest.approx(SH.se_lo(iv.estimate, len(x)), rel=0.15)


def test_paired_difference_is_zero_for_identical_series():
    x = np.random.default_rng(4).normal(0.0003, 0.01, 2000)
    iv, p = SH.bootstrap_difference(x, x, 300)
    assert iv.estimate == 0 and iv.low == 0 and iv.high == 0


def test_years_to_detect():
    # SR 0.5 a year: about 15 years of daily data for a 5% two-sided test
    assert SH.years_to_detect(0.5) == pytest.approx(1.96**2 * (1 + 0.25 / 252 / 2) / 0.25, rel=1e-9)
