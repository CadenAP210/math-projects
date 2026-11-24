"""Phase vocoder pitch shifting and pitch correction (the stretch goal)."""

import numpy as np
import pytest

from tunefx import pitch as P
from tunefx import tones as T
from tunefx import vocoder as V

RATE = 48000


def test_stft_round_trip_and_identity_shift():
    x = T.pluck(196.0, 1.0, RATE, seed=1)
    assert np.allclose(V.istft(V.stft(x), len(x)), x, atol=1e-12)
    assert np.allclose(V.pitch_shift(x, 1.0), x, atol=1e-10)


@pytest.mark.parametrize("semitones", [-5, -1, 0.3, 1, 4])
def test_shift_lands_on_the_requested_pitch(semitones):
    f = 220.0
    x = T.pluck(f, 1.5, RATE, decay=5, seed=2)
    r = 2 ** (semitones / 12)
    y = V.pitch_shift(x, r)
    g, _ = P.yin(y[24000:24000 + 4096], RATE)
    assert abs(T.cents(g, f * r)) < 0.2
    assert len(y) == len(x)


def test_formants_stay_put_when_asked():
    x, _, _ = V.sung_phrase(RATE, seconds=1.0)
    seg = slice(12000, 36000)
    up = V.pitch_shift(x, 2 ** (5 / 12), preserve_formants=True)
    naive = V.pitch_shift(x, 2 ** (5 / 12), preserve_formants=False)

    f = np.fft.rfftfreq(2048, 1 / RATE)
    band = (f > 300) & (f < 4000)

    def envelope_db(sig):
        S = np.mean(np.abs(V.stft(sig[seg])), axis=0)
        return 20 * np.log10(V._envelope(S[None, :], 30)[0][band])

    def distance(a, b):  # log-spectral distance with the overall level removed
        d = a - b
        return np.sqrt(np.mean((d - d.mean()) ** 2))

    base = envelope_db(x)
    kept, moved = distance(envelope_db(up), base), distance(envelope_db(naive), base)
    assert kept < 3.0 and moved > 1.5 * kept


def test_correction_pulls_notes_onto_the_scale():
    x, _, _ = V.sung_phrase(RATE)
    y, info = V.autotune(x, RATE, "C", "major", strength=1.0, retune=0.02)
    notes = info["notes"]
    _, fin = P.track(x, RATE)
    _, fout = P.track(y, RATE)
    before = np.nanmedian(V.off_scale_cents(fin, notes))
    after = np.nanmedian(V.off_scale_cents(fout, notes))
    assert before > 20 and after < 6


def test_strength_zero_changes_nothing():
    x, _, _ = V.sung_phrase(RATE, seconds=1.0)
    y, info = V.autotune(x, RATE, strength=0.0, preserve_formants=False)
    assert np.allclose(info["ratios"], 1.0) and np.allclose(y, x, atol=1e-9)


def test_streaming_corrector_is_live():
    import time

    x, _, _ = V.sung_phrase(RATE, seconds=2.0)
    sc = V.StreamingCorrector(RATE)
    t = time.perf_counter()
    out = np.concatenate([sc.push(x[i:i + 512]) for i in range(0, len(x) - 511, 512)])
    per_hop = (time.perf_counter() - t) / (len(out) / 512)
    assert per_hop < 512 / RATE
    _, f = P.track(out, RATE)
    assert np.nanmedian(V.off_scale_cents(f, V.scale_notes("C", "major"))) < 6
    ident = V.StreamingCorrector(RATE, strength=0.0, preserve_formants=False)
    o = np.concatenate([ident.push(x[i:i + 512]) for i in range(0, len(x) - 511, 512)])
    lat = 2048 - 512
    assert np.allclose(o[lat:], x[: len(o) - lat], atol=1e-9)


def test_hysteresis_holds_the_note_near_the_midpoint():
    notes = V.scale_notes("C", "major")
    # wobbling around the E–F midpoint (64.5) from below: stays on E until clearly nearer F
    seq = [64.3, 64.55, 64.45, 64.6, 64.4]
    cur = None
    picks = []
    for m in seq:
        cur = V.pick_target(m, notes, cur)
        picks.append(cur)
    assert picks == [64.0] * 5
    assert V.pick_target(64.9, notes, 64.0) == 65.0
