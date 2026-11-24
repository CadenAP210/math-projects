"""Three pitch detectors, from naive to YIN.

FFT peak. Window the frame, zero-pad, take the magnitude spectrum, and call the tallest bin the pitch (refined by a
parabola through the peak and its neighbours, in log magnitude). Simple, but it measures the *loudest partial*, not
the pitch: on a low E whose fundamental is weak it reads the 2nd or 3rd harmonic.

Autocorrelation. A periodic signal with period T matches itself shifted by T, so
    r(τ) = Σ_j x_j x_{j+τ}
peaks at τ = T, 2T, 3T, …. Pick the highest peak in the allowed lag range. Over a fixed frame of N samples the sum
at lag τ has only N − τ terms, so r is tilted down with lag. That tilt is what keeps the peak at T above the one at
2T, but it also drags the peak a little early: plain autocorrelation reads sharp, by several cents on a low E.
Dividing by N − τ ("unbiased") removes the tilt, and then the peaks at T, 2T, 3T are equally tall and noise picks
among them: octave errors. Either way you lose something.

YIN (de Cheveigné & Kawahara, 2002) fixes this in four steps:
  1. Difference function d(τ) = Σ_j (x_j − x_{j+τ})², zero at the true period. It's built from autocorrelations,
        d(τ) = r_t(0) + r_{t+τ}(0) − 2 r_t(τ),
     so the whole curve costs a couple of FFTs (Wiener–Khinchin) instead of O(W²) multiplies.
  2. Cumulative mean normalisation d'(τ) = d(τ) / ((1/τ) Σ_{j≤τ} d(j)), with d'(0) = 1. This stops τ = 0 winning,
     and puts the dips on a common scale: d' near 0 means "very periodic at this lag".
  3. Absolute threshold: take the *first* lag where d' dips below a threshold (0.1–0.15), then walk down to the
     bottom of that dip. Taking the first good dip rather than the deepest one is what removes octave-low errors:
     the dip at 2T is about as deep as the one at T, but T comes first.
  4. Parabolic interpolation around the minimum for sub-sample accuracy; then f = rate / τ.
The value d'(τ*) is the "aperiodicity", a confidence measure: small for a clean note, near 1 for noise.
"""

from __future__ import annotations

import numpy as np


def _parabola(y_left: float, y_mid: float, y_right: float) -> float:
    """Offset (in samples, within ±0.5) of the vertex of the parabola through three equally spaced points."""
    den = y_left - 2.0 * y_mid + y_right
    if den == 0:
        return 0.0
    return float(np.clip(0.5 * (y_left - y_right) / den, -0.5, 0.5))


def _lags(rate: float, fmin: float, fmax: float, n: int) -> tuple[int, int]:
    lo = max(2, int(np.floor(rate / fmax)))
    hi = min(n - 2, int(np.ceil(rate / fmin)))
    return lo, hi


def fft_peak(frame, rate: float, fmin: float = 60.0, fmax: float = 1200.0, pad: int = 4):
    """Tallest spectral peak between fmin and fmax (Hann window, zero-padded, log-parabolic refinement).

    Returns (frequency, peak magnitude relative to the frame's energy). Zero padding interpolates the spectrum but
    doesn't sharpen it: resolution is still rate / len(frame) before the parabola fit.
    """
    x = np.asarray(frame, float)
    x = x - x.mean()
    n = len(x)
    size = 1 << int(np.ceil(np.log2(n * pad)))
    spec = np.abs(np.fft.rfft(x * np.hanning(n), size))
    bin_hz = rate / size
    lo = max(1, int(fmin / bin_hz))
    hi = min(len(spec) - 2, int(fmax / bin_hz) + 1)
    if hi <= lo:
        return None, 0.0
    k = lo + int(np.argmax(spec[lo:hi + 1]))
    if spec[k] <= 0:
        return None, 0.0
    lg = np.log(spec[k - 1: k + 2] + 1e-300)
    f = (k + _parabola(*lg)) * bin_hz
    return float(f), float(spec[k] / (np.sqrt(np.sum(x * x) * n) + 1e-300))


def autocorrelation(frame, rate: float, fmin: float = 60.0, fmax: float = 1200.0, unbiased: bool = False):
    """Highest normalised autocorrelation peak in the lag range. Returns (frequency, r(τ)/r(0)).

    unbiased=True divides r(τ) by the N − τ terms it sums, which removes the sharp bias of the plain version but
    makes the peaks at T, 2T, 3T equally tall, so it often picks a multiple of the period: an octave error.
    """
    x = np.asarray(frame, float)
    x = x - x.mean()
    n = len(x)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    X = np.fft.rfft(x, size)
    r = np.fft.irfft(X * np.conj(X), size)[:n]
    if unbiased:
        r = r * n / (n - np.arange(n))
    if r[0] <= 0:
        return None, 0.0
    r = r / r[0]
    lo, hi = _lags(rate, fmin, fmax, n)
    if hi <= lo + 1:
        return None, 0.0
    seg = r[lo:hi + 1]
    # Only local maxima count; otherwise the edge of the range (still on the τ = 0 slope) can win.
    peaks = np.flatnonzero((seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:])) + 1
    if len(peaks) == 0:
        return None, 0.0
    k = lo + int(peaks[np.argmax(seg[peaks])])
    tau = k + _parabola(r[k - 1], r[k], r[k + 1])
    return float(rate / tau), float(r[k])


def difference(frame, max_lag: int) -> np.ndarray:
    """YIN step 1: d(τ) for τ = 0 … max_lag − 1, over a window of W = len(frame) − max_lag samples.

    d(τ) = Σ_{j<W} (x_j − x_{j+τ})² = e(0) + e(τ) − 2 r(τ), where e(τ) = Σ_{j<W} x_{j+τ}² comes from a running sum
    of squares and r(τ) = Σ_{j<W} x_j x_{j+τ} is one FFT cross-correlation.
    """
    x = np.asarray(frame, float)
    n = len(x)
    w = n - max_lag
    if w <= 0:
        raise ValueError("frame must be longer than max_lag")
    size = 1 << int(np.ceil(np.log2(n + w)))
    r = np.fft.irfft(np.fft.rfft(x, size) * np.conj(np.fft.rfft(x[:w], size)), size)[:max_lag]
    sq = np.concatenate(([0.0], np.cumsum(x * x)))
    e = sq[w: w + max_lag] - sq[:max_lag]  # e(τ) = Σ_{j<W} x_{j+τ}²
    d = e[0] + e - 2.0 * r
    d[0] = 0.0
    return np.maximum(d, 0.0)


def cmnd(d: np.ndarray) -> np.ndarray:
    """YIN step 2: cumulative mean normalised difference d'(τ)."""
    out = np.ones_like(d)
    tau = np.arange(1, len(d))
    run = np.cumsum(d[1:])
    with np.errstate(divide="ignore", invalid="ignore"):
        out[1:] = np.where(run > 0, d[1:] * tau / run, 1.0)
    return out


def yin(frame, rate: float, fmin: float = 60.0, fmax: float = 1200.0, threshold: float = 0.12, detail: bool = False):
    """YIN pitch. Returns (frequency or None, aperiodicity d'(τ*)); with detail=True also the d' curve and τ*.

    The window is the frame minus the longest lag, so a frame should hold at least two periods of fmin.
    """
    x = np.asarray(frame, float)
    n = len(x)
    max_lag = min(int(np.ceil(rate / fmin)) + 2, n // 2)
    lo = max(2, int(np.floor(rate / fmax)))
    d = difference(x - x.mean(), max_lag)
    dp = cmnd(d)
    hi = max_lag - 2
    tau = None
    below = np.flatnonzero(dp[lo:hi] < threshold)
    if len(below):
        k = lo + int(below[0])
        while k + 1 < hi and dp[k + 1] < dp[k]:  # walk to the bottom of this dip
            k += 1
        tau = k
    else:
        # No lag is periodic enough. Fall back to the global minimum, but report it as unreliable.
        tau = lo + int(np.argmin(dp[lo:hi])) if hi > lo else None
    if tau is None or tau < 1 or tau + 1 >= len(dp):
        out = (None, 1.0)
        return out + ((dp, None),) if detail else out
    best = tau + _parabola(dp[tau - 1], dp[tau], dp[tau + 1])
    aperiodicity = float(dp[tau])
    f = float(rate / best) if aperiodicity < max(threshold, 0.35) else None
    if detail:
        return f, aperiodicity, (dp, best)
    return f, aperiodicity


def autocorrelation_unbiased(frame, rate: float, fmin: float = 60.0, fmax: float = 1200.0):
    return autocorrelation(frame, rate, fmin, fmax, unbiased=True)


METHODS = {"fft": fft_peak, "autocorrelation": autocorrelation, "unbiased": autocorrelation_unbiased, "yin": yin}
LABELS = {"fft": "FFT peak", "autocorrelation": "Autocorrelation", "unbiased": "Autocorrelation, unbiased",
          "yin": "YIN"}


def detect(frame, rate: float, method: str = "yin", **kw):
    return METHODS[method](frame, rate, **kw)


def track(signal, rate: float, method: str = "yin", frame: int = 2048, hop: int = 512, **kw):
    """Pitch for each frame of a signal. Returns (times, frequencies) with NaN where a frame has no pitch."""
    x = np.asarray(signal, float)
    starts = range(0, max(1, len(x) - frame + 1), hop)
    times, freqs = [], []
    for s in starts:
        seg = x[s: s + frame]
        if len(seg) < frame:
            break
        f, _ = detect(seg, rate, method, **kw)
        times.append((s + frame / 2) / rate)
        freqs.append(np.nan if f is None else f)
    return np.array(times), np.array(freqs)


class Tuner:
    """Block-by-block tuner: feed audio blocks as they arrive, read a smoothed note.

    Keeps the last `frame` samples in a ring; each call analyses the newest frame if it's loud enough. The reading
    is the median of the last few estimates (in cents, so a stray octave error can't drag it), which is what makes
    a needle hold still on a decaying string.
    """

    def __init__(self, rate: float, frame: int = 2048, method: str = "yin", gate_db: float = -50.0, smooth: int = 5,
                 fmin: float = 60.0, fmax: float = 1200.0):
        self.rate, self.frame, self.method = rate, frame, method
        self.gate = 10 ** (gate_db / 20)
        self.buf = np.zeros(frame)
        self.history: list[float] = []
        self.smooth = smooth
        self.kw = {"fmin": fmin, "fmax": fmax}

    def push(self, block) -> dict | None:
        b = np.asarray(block, float)[-self.frame:]
        self.buf = np.concatenate((self.buf[len(b):], b))
        level = float(np.sqrt(np.mean(self.buf ** 2)))
        if level < self.gate:
            self.history.clear()
            return None
        f, conf = detect(self.buf, self.rate, self.method, **self.kw)
        if f is None:
            return None
        self.history = (self.history + [f])[-self.smooth:]
        ref = self.history[-1]
        # Median in log-frequency, ignoring readings more than half an octave away from the newest one.
        near = [h for h in self.history if abs(1200 * np.log2(h / ref)) < 600]
        smooth_f = float(2 ** np.median(np.log2(near)))
        from .tones import nearest_note

        out = nearest_note(smooth_f)
        out.update({"freq": smooth_f, "raw": f, "confidence": conf, "level": level})
        return out
