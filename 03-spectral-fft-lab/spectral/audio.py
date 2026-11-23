"""Spectrograms and pitch, with the FFT from this project.

Spectrogram: slide a Hann window along the signal, FFT each frame, keep |X|² in decibels. The window tapers
the frame's ends to zero. Without it the frame's edges act like a jump, and that jump leaks energy into every
bin.

Pitch: YIN (de Cheveigné & Kawahara, 2002). For each lag τ the squared difference between the frame and itself
shifted by τ is

    d(τ) = Σ (x_j − x_{j+τ})² = e₀ + e_τ − 2 r(τ),

where r is the autocorrelation and e the energies of the two windows. The autocorrelation comes from the FFT
by Wiener–Khinchin: r = IFFT(|FFT(x)|²) after zero padding, so it costs O(N log N) rather than O(N²). YIN
normalises d by its running mean, takes the shortest lag with a deep enough dip, and refines it with a parabola
through the three points around the minimum. Because it looks for the period of the waveform, not the
loudest peak in the spectrum, it finds the fundamental even when the fundamental itself is missing.
"""

from __future__ import annotations

import numpy as np

from .fft import fft, ifft, rfft

NOTE_NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]


def hann(n: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def spectrogram(x, frame: int = 2048, hop: int = 512, rate: float = 44100.0, floor_db: float = -100.0):
    """Power in dB, shape (frames, frame/2 + 1), plus the frame times and bin frequencies."""
    x = np.asarray(x, float)
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    starts = np.arange(0, len(x) - frame + 1, hop)
    frames = np.stack([x[s: s + frame] for s in starts]) * hann(frame)
    P = np.abs(rfft(frames)) ** 2 / (np.sum(hann(frame)) ** 2 / 4)  # a full-scale sine peaks at 0 dB
    db = 10 * np.log10(np.maximum(P, 10 ** (floor_db / 10)))
    return db, (starts + frame / 2) / rate, np.arange(frame // 2 + 1) * rate / frame


def autocorrelation(x) -> np.ndarray:
    """r(τ) = Σ_j x_j x_{j+τ}, by FFT with zero padding to avoid wrap-around."""
    x = np.asarray(x, float)
    n = x.shape[-1]
    m = 1 << (2 * n - 1).bit_length()
    X = fft(np.concatenate([x, np.zeros(x.shape[:-1] + (m - n,))], axis=-1))
    return ifft(np.abs(X) ** 2).real[..., :n]


def yin(frame, rate: float, fmin: float = 60.0, fmax: float = 1200.0, threshold: float = 0.12):
    """Fundamental frequency of one frame and an aperiodicity score (0 = perfectly periodic), or (None, 1)."""
    x = np.asarray(frame, float)
    x = x - x.mean()
    n = len(x)
    W = n // 2  # integration window; lags up to n/2
    tau_max = min(W - 1, int(rate / fmin))
    tau_min = max(2, int(rate / fmax))
    if tau_max <= tau_min + 2 or not np.any(x):
        return None, 1.0
    # d(τ) over the first W samples: e₀ + e_τ − 2 r_W(τ). r_W needs the windowed version, built from FFT
    # cross-correlation of the first W samples with the whole frame.
    head = np.concatenate([x[:W], np.zeros(n - W)])
    m = 1 << (2 * n - 1).bit_length()
    cross = ifft(np.conj(fft(np.pad(head, (0, m - n)))) * fft(np.pad(x, (0, m - n)))).real[:W]
    sq = np.concatenate([[0.0], np.cumsum(x * x)])
    e0 = sq[W]
    etau = sq[np.arange(W) + W] - sq[np.arange(W)]
    d = e0 + etau - 2 * cross
    d[0] = 0.0
    # Cumulative mean normalised difference.
    cmnd = np.ones(W)
    run = np.cumsum(d[1:])
    cmnd[1:] = d[1:] * np.arange(1, W) / np.where(run > 0, run, 1)
    seg = cmnd[tau_min: tau_max + 1]
    # Candidate periods are the local minima of the normalised difference. The true period and all its
    # multiples dip, and noise raises every dip by about the same amount, so "the first dip under a fixed
    # threshold" can skip the true period when its dip sits just above the threshold. Instead: find the
    # deepest dip, then take the shortest lag whose dip is under the threshold or nearly as deep.
    mins = np.flatnonzero((seg[1:-1] <= seg[:-2]) & (seg[1:-1] <= seg[2:])) + 1
    if len(mins) == 0:
        return None, 1.0
    best = float(seg[mins].min())
    if best > 0.45:
        return None, best
    good = mins[seg[mins] <= max(threshold, best + 0.1 * (1 - best))]
    i = int(good[0])
    # Noise makes a dip jagged, so the first point found can sit on its slope. Take the lowest point within
    # ±10% of that lag, which stays inside the same dip.
    t0 = i + tau_min
    lo, hi = max(tau_min, int(t0 * 0.9)), min(tau_max, int(t0 * 1.1) + 1)
    tau = lo + int(np.argmin(d[lo: hi + 1]))
    # Parabolic interpolation around the minimum, on the raw d: the normalised curve has a slope of its own
    # (it is d times τ over a running sum), which would pull the vertex sideways.
    if 1 <= tau < W - 1:
        a, b, c = d[tau - 1], d[tau], d[tau + 1]
        den = a - 2 * b + c
        shift = 0.5 * (a - c) / den if den > 0 else 0.0
    else:
        shift = 0.0
    return rate / (tau + shift), float(cmnd[tau])


def track(x, rate: float, frame: int = 2048, hop: int = 512, **kw):
    """Pitch for every frame; None where the frame isn't periodic enough."""
    x = np.asarray(x, float)
    out = []
    for s in range(0, max(1, len(x) - frame + 1), hop):
        f, ap = yin(x[s: s + frame], rate, **kw)
        out.append((f, ap))
    return out


def note(freq: float, a4: float = 440.0):
    """Nearest equal-tempered note and the offset from it in cents."""
    midi = 69 + 12 * np.log2(freq / a4)
    m = int(round(midi))
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}", float(100 * (midi - m)), m


def tone(freqs, rate: float = 44100.0, seconds: float = 0.5, harmonics=(1.0, 0.5, 0.33, 0.25), noise: float = 0.0,
         vibrato: float = 0.0, seed: int = 0, skip_fundamental: bool = False):
    """A test signal: a sequence of harmonic notes (each a frequency in Hz), optionally with vibrato and noise."""
    rng = np.random.default_rng(seed)
    parts = []
    for f in freqs:
        t = np.arange(int(rate * seconds)) / rate
        inst = f * (1 + vibrato * np.sin(2 * np.pi * 5.5 * t))
        phase = 2 * np.pi * np.cumsum(inst) / rate
        y = sum(a * np.sin((h + 1) * phase) for h, a in enumerate(harmonics) if not (skip_fundamental and h == 0))
        env = np.minimum(1, np.minimum(t / 0.02, (seconds - t) / 0.02))
        parts.append(env * y / sum(harmonics))
    y = np.concatenate(parts)
    return y + noise * rng.standard_normal(len(y))
