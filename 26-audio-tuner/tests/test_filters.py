"""Bilinear-transform biquads, the fast block filter, and measurement against theory."""

import numpy as np
import pytest
from scipy import signal

from tunefx import filters as F
from tunefx import measure as M

RATE = 48000


def cookbook(kind, f0, q, g):
    A = 10 ** (g / 40)
    w = 2 * np.pi * f0 / RATE
    c, s = np.cos(w), np.sin(w)
    al = s / (2 * q)
    sA = np.sqrt(A)
    if kind == "lowpass":
        b, a = [(1 - c) / 2, 1 - c, (1 - c) / 2], [1 + al, -2 * c, 1 - al]
    elif kind == "highpass":
        b, a = [(1 + c) / 2, -(1 + c), (1 + c) / 2], [1 + al, -2 * c, 1 - al]
    elif kind == "peaking":
        b, a = [1 + al * A, -2 * c, 1 - al * A], [1 + al / A, -2 * c, 1 - al / A]
    elif kind == "lowshelf":
        b = [A * ((A + 1) - (A - 1) * c + 2 * sA * al), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - 2 * sA * al)]
        a = [(A + 1) + (A - 1) * c + 2 * sA * al, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - 2 * sA * al]
    else:
        b = [A * ((A + 1) + (A - 1) * c + 2 * sA * al), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - 2 * sA * al)]
        a = [(A + 1) - (A - 1) * c + 2 * sA * al, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - 2 * sA * al]
    return np.array(b) / a[0], np.array(a) / a[0]


@pytest.mark.parametrize("kind", F.KINDS)
@pytest.mark.parametrize("f0,q,g", [(100, 0.7071, 6), (1000, 2.0, -9), (12000, 0.5, 12)])
def test_matches_audio_eq_cookbook(kind, f0, q, g):
    b, a = F.design(kind, f0, RATE, q, g)
    rb, ra = cookbook(kind, f0, q, g)
    assert np.allclose(b, rb, atol=1e-12) and np.allclose(a, ra, atol=1e-12)


def test_matches_scipy_bilinear_with_prewarp():
    f0 = 2500.0
    w0 = 2 * np.pi * f0
    num, den = F.prototype("peaking", 1.3, 7.0)
    # prototype in s/w0 → physical s: coefficient of s^k divides by w0^k; scipy wants descending powers
    bs = [num[2] / w0 ** 2, num[1] / w0, num[0]]
    as_ = [den[2] / w0 ** 2, den[1] / w0, den[0]]
    fs_warp = w0 / (2 * np.tan(w0 / (2 * RATE)))  # prewarp: K = tan(w0/2fs)
    rb, ra = signal.bilinear(bs, as_, fs=fs_warp)
    b, a = F.design("peaking", f0, RATE, 1.3, 7.0)
    assert np.allclose(b, rb / ra[0]) and np.allclose(a, ra / ra[0])


def test_prewarping_puts_the_design_frequency_exactly():
    f0 = 15000.0  # far from DC, where an unwarped design would land noticeably low
    b, a = F.design("peaking", f0, RATE, 2.0, 9.0)
    f = np.linspace(f0 - 300, f0 + 300, 6001)
    h = F.db(F.freqz(b, a, f, RATE))
    assert abs(f[np.argmax(h)] - f0) < 0.2 and h.max() == pytest.approx(9.0, abs=1e-6)
    b, a = F.design("lowpass", 1000, RATE, 0.7071)
    assert F.db(F.freqz(b, a, [1000], RATE))[0] == pytest.approx(-3.0103, abs=1e-3)  # |H| = Q at f0


def test_freqz_and_poles_agree_with_scipy():
    b, a = F.design("peaking", 700, RATE, 4.0, 12)
    f = np.geomspace(20, 20000, 50)
    _, h = signal.freqz(b, a, worN=f, fs=RATE)
    assert np.allclose(F.freqz(b, a, f, RATE), h)
    z, p = F.poles_zeros(b, a)
    assert np.all(np.abs(p) < 1) and F.is_stable(a)
    # the peak is at the poles' angle
    assert abs(np.abs(np.angle(p[0])) / (2 * np.pi) * RATE - 700) < 15
    assert not F.is_stable([1.0, -2.0, 1.01])


@pytest.mark.parametrize("kind", F.KINDS)
def test_fast_filter_equals_lfilter_and_loop(kind):
    x = np.random.default_rng(1).standard_normal(5001)
    b, a = F.design(kind, 300, RATE, 5.0, 6.0)
    ref = signal.lfilter(b, a, x)
    assert np.allclose(F.lfilter(b, a, x), ref, atol=1e-11)
    assert np.allclose(F.lfilter_loop(b, a, x[:500]), ref[:500], atol=1e-12)
    bq = F.Biquad(b, a, block=64)
    chunks = np.concatenate([bq.process(c) for c in np.array_split(x, 23)])
    assert np.allclose(chunks, ref, atol=1e-11)


def test_cascade_is_the_product():
    secs = [F.design("lowshelf", 100, RATE, 0.7, 4), F.design("peaking", 2000, RATE, 1.0, -6)]
    f = np.geomspace(20, 20000, 40)
    h = F.cascade_freqz(secs, f, RATE)
    assert np.allclose(F.db(h), F.db(F.freqz(*secs[0], f, RATE)) + F.db(F.freqz(*secs[1], f, RATE)))


@pytest.mark.parametrize("kind", F.KINDS)
def test_measured_response_matches_transfer_function(kind):
    b, a = F.design(kind, 1000, RATE, 1.5, 9.0)
    f = M.log_freqs(30, 18000, 80)
    theory = F.db(F.freqz(b, a, f, RATE))
    run = lambda x: F.lfilter(b, a, x)  # noqa: E731
    sweep = F.db(M.sweep_response(run, RATE, f))
    noise, coh = M.noise_response(run, RATE, f)
    band = theory > -40
    assert np.max(np.abs(sweep - theory)[band]) < 0.1
    assert np.max(np.abs(F.db(noise) - theory)[band]) < 0.1 and coh[band].min() > 0.99
