import numpy as np
import pytest

from spectral import audio as A

RATE = 44100


@pytest.mark.parametrize("f", [65.4, 82.4, 110.0, 196.0, 261.6, 440.0, 659.3, 987.8])
def test_yin_clean_tones(f):
    y = A.tone([f], RATE, 0.2)
    est, aperiodic = A.yin(y[2000:4048], RATE)
    assert abs(1200 * np.log2(est / f)) < 1  # within a cent
    assert aperiodic < 0.05


def test_yin_missing_fundamental():
    y = A.tone([200.0], RATE, 0.3, skip_fundamental=True)
    est, _ = A.yin(y[4000:6048], RATE)
    assert abs(est - 200) < 0.5


def test_yin_in_noise_is_unbiased():
    errs = []
    for f in np.geomspace(80, 1000, 25):
        y = A.tone([f], RATE, 0.2, noise=0.15, seed=int(f))
        est, _ = A.yin(y[2000:4048], RATE)
        errs.append(1200 * np.log2(est / f))
    errs = np.array(errs)
    assert np.abs(errs).max() < 50  # never an octave error (1200 cents)
    assert abs(errs.mean()) < 3


def test_yin_rejects_noise_and_silence():
    assert A.yin(np.random.default_rng(0).standard_normal(2048), RATE)[0] is None
    assert A.yin(np.zeros(2048), RATE)[0] is None


def test_autocorrelation_matches_direct():
    x = np.random.default_rng(1).standard_normal(300)
    direct = np.array([np.dot(x[: 300 - t], x[t:]) for t in range(300)])
    assert np.allclose(A.autocorrelation(x), direct)


def test_spectrogram_calibration_and_peak():
    y = 0.5 * np.sin(2 * np.pi * 1000 * np.arange(RATE // 2) / RATE)
    db, t, f = A.spectrogram(y, frame=4096, hop=1024, rate=RATE)
    peak = db[3].argmax()
    assert abs(f[peak] - 1000) <= RATE / 4096
    assert abs(db[3].max() - 20 * np.log10(0.5)) < 1.5  # a sine of amplitude a peaks near 20 log₁₀ a dB


def test_note_names():
    assert A.note(440.0)[:2] == ("A4", 0.0)
    name, cents, midi = A.note(261.63)
    assert name == "C4" and abs(cents) < 1 and midi == 60
    assert A.note(445.0)[0] == "A4" and 19 < A.note(445.0)[1] < 20


def test_tracking_a_melody():
    notes = [261.63, 329.63, 392.0, 523.25]
    y = A.tone(notes, RATE, 0.25)
    pitches = [p for p, _ in A.track(y, RATE, hop=1024) if p]
    names = {A.note(p)[0] for p in pitches}
    assert {"C4", "E4", "G4", "C5"} <= names
