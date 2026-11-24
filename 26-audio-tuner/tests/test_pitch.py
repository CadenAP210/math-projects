"""Notes and the three pitch detectors."""

import numpy as np
import pytest

from tunefx import pitch as P
from tunefx import tones as T

RATE = 48000


def test_note_arithmetic():
    assert T.midi_to_freq(69) == pytest.approx(440.0)
    assert T.midi_to_freq(40) == pytest.approx(82.4069, abs=1e-4)  # low E
    assert T.freq_to_midi(T.midi_to_freq(57.3)) == pytest.approx(57.3)
    assert T.cents(440 * 2 ** (1 / 1200), 440) == pytest.approx(1.0)
    n = T.nearest_note(442.0)
    assert n["name"] == "A4" and n["cents"] == pytest.approx(1200 * np.log2(442 / 440))
    assert T.note_name(61) == "C♯4"


def test_pluck_partials_follow_inharmonicity():
    B = 2e-4
    x = T.pluck(110.0, 2.0, RATE, inharmonicity=B, decay=4.0, seed=1)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    for n in (1, 4, 8):
        expect = n * 110.0 * np.sqrt(1 + B * n * n)
        band = (f > expect - 15) & (f < expect + 15)
        assert abs(f[band][np.argmax(spec[band])] - expect) < 0.6


def test_difference_function_matches_brute_force():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(300)
    d = P.difference(x, 100)
    W = 200
    brute = np.array([np.sum((x[:W] - x[t:t + W]) ** 2) for t in range(100)])
    assert np.allclose(d, brute, atol=1e-9)
    dp = P.cmnd(d)
    assert dp[0] == 1.0 and np.all(dp >= 0)


@pytest.mark.parametrize("method,tol", [("yin", 0.2), ("fft", 1.0)])
def test_sines_across_the_guitar_range(method, tol):
    for f in (82.41, 110.0, 196.0, 329.63, 659.26):
        x = T.sine(f, 0.1, RATE)[:2048]
        g, _ = P.detect(x, RATE, method)
        assert abs(T.cents(g, f)) < tol, (method, f, T.cents(g, f))


def test_plain_autocorrelation_reads_sharp_on_low_notes():
    # Σ x_j x_{j+τ} over a fixed frame has N − τ terms, so r(τ) is tilted down with lag and its peak lands early:
    # the reading is sharp, worst for long periods. YIN's d(τ) sums over the same W samples at every lag instead.
    errs = [T.cents(P.autocorrelation(T.sine(f, 0.1, RATE)[:2048], RATE)[0], f) for f in (82.41, 110.0, 146.83, 329.63)]
    assert min(errs) > 0 and max(errs) > 5
    assert all(abs(T.cents(P.yin(T.sine(f, 0.1, RATE)[:2048], RATE)[0], f)) < 0.1 for f in (82.41, 110.0, 146.83))


@pytest.mark.parametrize("name,m", T.STRINGS)
def test_yin_on_ideal_strings(name, m):
    f0 = float(T.midi_to_freq(m))
    x = T.pluck(f0, 0.5, RATE, seed=m)
    g, ap = P.yin(x[4800:4800 + 2048], RATE)
    assert abs(T.cents(g, f0)) < 0.1 and ap < 0.1


def test_weak_fundamental_fools_fft_peak_not_yin():
    f0 = float(T.midi_to_freq(40))
    x = T.pluck(f0, 0.5, RATE, fundamental_db=-20, seed=4)[4800:4800 + 2048]
    g_fft, _ = P.fft_peak(x, RATE)
    g_yin, _ = P.yin(x, RATE)
    assert abs(T.cents(g_fft, f0) - 1200) < 5  # reads the octave
    assert abs(T.cents(g_yin, f0)) < 0.5


def test_yin_first_dip_avoids_octave_low():
    # Equal 1st and 2nd harmonics make the dips at T and 2T similar; the first-below-threshold rule takes T.
    f = 150.0
    t = np.arange(2048) / RATE
    x = np.sin(2 * np.pi * f * t) + np.sin(2 * np.pi * 2 * f * t + 0.3)
    g, _ = P.yin(x, RATE)
    assert abs(T.cents(g, f)) < 0.5


def test_noise_has_no_pitch():
    x = T.noise(0.05, RATE, seed=3)[:2048]
    f, ap = P.yin(x, RATE)
    assert f is None and ap > 0.35


def test_track_and_tuner():
    f0 = float(T.midi_to_freq(45))
    x = T.pluck(f0 * 2 ** (12 / 1200), 1.0, RATE, seed=2)  # 12 cents sharp
    times, freqs = P.track(x, RATE)
    assert len(times) == len(freqs) and np.nanmedian(np.abs(T.cents(freqs, f0) - 12)) < 0.5
    tuner = Tuner = P.Tuner(RATE)
    assert tuner.push(np.zeros(512)) is None  # below the gate
    reading = None
    for s in range(0, 24000, 512):
        reading = tuner.push(x[s:s + 512]) or reading
    assert reading["name"] == "A2" and abs(reading["cents"] - 12) < 0.5
