"""Real-time pitch correction with a phase vocoder (the stretch goal).

Short-time Fourier transform. Cut the signal into overlapping windowed frames (N samples, hop R) and FFT each.
A steady sinusoid at frequency ω shows up as a peak near bin k ≈ ωN/2π, and its phase advances by ωR between
frames. That phase advance is the vocoder's key measurement: the bin centre only tells you ω to within one bin
(rate/N ≈ 23 Hz here), but the phase difference pins it down exactly,

    ω = 2πk/N + princarg(φ_m − φ_{m−1} − 2πkR/N) / R,

where princarg wraps into (−π, π].

Shifting pitch by a ratio r (Laroche & Dolson, 1999). For every spectral peak:
  1. measure its true frequency ω from the phase advance;
  2. move the peak, with the bins around it out to the neighbouring valleys (its "region of influence"), up to bin
     round(r·k) — an integer shift, so the peak's shape is kept;
  3. give the moved peak the phase it needs to sound at r·ω: its synthesis phase advances by r·ω·R per hop.
     Rotating the whole region by the same angle ("phase locking") keeps the bins around the peak coherent, which is
     what removes the classic phasey, smeared sound of a bin-by-bin vocoder.
Because the frequency is carried by the phase advance, the integer bin shift doesn't quantise the pitch: the
synthesised partial sits at r·ω exactly. r may change from frame to frame, which is what pitch correction needs.

Formants. Shifting the whole spectrum also shifts the vocal-tract resonances (the chipmunk effect). With
preserve_formants the spectral envelope is estimated by cepstral smoothing (keep the low quefrencies of
log|X|), divided out before the shift and multiplied back after it, so only the harmonic fine structure moves.

Correction. Track the input's pitch with YIN, find the nearest note in the chosen scale, and set
r = (target / f)^strength per frame. A retune time smooths r in log-frequency: 0 ms snaps instantly (the robotic
"hard tune" sound), 50–100 ms follows the singer more naturally and keeps vibrato.
"""

from __future__ import annotations

import numpy as np

from . import pitch as P
from . import tones

SCALES = {
    "chromatic": list(range(12)),
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "pentatonic": [0, 2, 4, 7, 9],
}
KEYS = {name: i for i, name in enumerate(tones.NAMES)}


def princarg(phase):
    return (np.asarray(phase) + np.pi) % (2 * np.pi) - np.pi


def stft(x, n: int = 2048, hop: int = 512) -> np.ndarray:
    x = np.asarray(x, float)
    pad = np.concatenate((np.zeros(n), x, np.zeros(n)))
    frames = 1 + (len(pad) - n) // hop
    idx = np.arange(frames)[:, None] * hop + np.arange(n)[None, :]
    return np.fft.rfft(pad[idx] * np.hanning(n), axis=1)


def istft(X, length: int, n: int = 2048, hop: int = 512) -> np.ndarray:
    """Weighted overlap-add with the same Hann window, normalised by the summed squared window."""
    w = np.hanning(n)
    frames = np.fft.irfft(X, n, axis=1) * w
    total = (len(X) - 1) * hop + n
    out = np.zeros(total)
    norm = np.zeros(total)
    for m in range(len(X)):
        out[m * hop: m * hop + n] += frames[m]
        norm[m * hop: m * hop + n] += w * w
    out = out / np.maximum(norm, 1e-8)
    return out[n: n + length]


def _envelope(mag: np.ndarray, lifter: int) -> np.ndarray:
    """Spectral envelope by cepstral smoothing (rows are frames)."""
    n = 2 * (mag.shape[1] - 1)
    c = np.fft.irfft(np.log(mag + 1e-9), n, axis=1)
    c[:, lifter: n - lifter + 1] = 0.0
    return np.exp(np.fft.rfft(c, n, axis=1).real)


class PhaseLockedShifter:
    """The per-frame step of the Laroche–Dolson shifter, vectorised over peaks. Keeps the analysis phase of the
    last frame and the synthesis phase of every output bin, so it can run frame by frame on a live stream."""

    def __init__(self, n: int = 2048, hop: int = 512):
        self.n, self.hop = n, hop
        self.K = n // 2 + 1
        self.bins = np.arange(self.K)
        self.expected = 2 * np.pi * self.bins * hop / n
        self.prev_phase = None
        self.synth = np.zeros(self.K)
        self.silent = True

    def frame(self, mag: np.ndarray, phase: np.ndarray, ratio: float) -> np.ndarray:
        """Shift one frame (given as magnitude and phase) by `ratio`; returns the output spectrum's magnitude and
        phase as a complex array."""
        K, hop = self.K, self.hop
        onset = self.prev_phase is None or self.silent
        if self.prev_phase is None:
            self.prev_phase = phase - self.expected
        dphi = princarg(phase - self.prev_phase - self.expected)
        self.prev_phase = phase
        omega = 2 * np.pi * self.bins / self.n + dphi / hop  # true frequency per bin, rad/sample
        floor = mag.max() * 1e-3  # peaks within 60 dB of the loudest
        pk = np.flatnonzero((mag[1:-1] > mag[:-2]) & (mag[1:-1] >= mag[2:]) & (mag[1:-1] > floor)) + 1
        self.silent = len(pk) == 0
        if self.silent:
            return np.zeros(K, complex)
        # Region of influence of each peak: the bins up to halfway to its neighbours.
        edges = np.concatenate(([0], (pk[:-1] + pk[1:]) // 2 + 1))
        region = np.searchsorted(edges, self.bins, side="right") - 1
        k2 = np.rint(ratio * pk).astype(int)
        theta = self.synth[np.clip(k2, 0, K - 1)] + ratio * omega[pk] * hop  # phase each moved peak needs
        # A peak with nothing before it (first frame, or after silence) keeps its own phase, so at ratio 1 the output
        # is the input exactly.
        rot = np.zeros(len(pk)) if onset else theta - phase[pk]
        dst = self.bins + (k2 - pk)[region]
        good = (dst >= 0) & (dst < K) & (k2[region] > 0) & (k2[region] < K - 1)
        src = self.bins[good]
        dst = dst[good]
        order = np.argsort(mag[src], kind="stable")  # where two regions land on one bin, the louder (written last) wins
        src, dst = src[order], dst[order]
        out_mag = np.zeros(K)
        out_ph = np.zeros(K)
        out_mag[dst] = mag[src]
        out_ph[dst] = phase[src] + rot[region[src]]
        self.synth[dst] = out_ph[dst]
        return out_mag * np.exp(1j * out_ph)


def pitch_shift(x, ratios, n: int = 2048, hop: int = 512, preserve_formants: bool = False, lifter: int = 40):
    """Shift pitch by ratios[m] in STFT frame m (a scalar shifts every frame). Length is preserved."""
    x = np.asarray(x, float)
    X = stft(x, n, hop)
    M = X.shape[0]
    r = np.full(M, float(ratios)) if np.ndim(ratios) == 0 else np.asarray(ratios, float)
    if len(r) != M:
        r = np.interp(np.arange(M), np.linspace(0, M - 1, len(r)), r)
    mag = np.abs(X)
    phase = np.angle(X)
    env = _envelope(mag, lifter) if preserve_formants else np.ones_like(mag)
    shifter = PhaseLockedShifter(n, hop)
    Y = np.empty_like(X)
    for m in range(M):
        Y[m] = shifter.frame(mag[m] / env[m], phase[m], r[m]) * env[m]
    return istft(Y, len(x), n, hop)


class StreamingCorrector:
    """Live pitch correction: push `hop` samples, get `hop` samples back, `n` samples later.

    Each push: slide the input window, YIN on it, pick the target note, smooth the ratio, shift this one frame,
    and overlap-add it into the output. With a Hann window at hop = n/4 the squared windows sum to 1.5, so the
    overlap-add needs only a constant rescale.
    """

    def __init__(self, rate: float, key: str = "C", scale: str = "major", strength: float = 1.0, retune: float = 0.02,
                 n: int = 2048, hop: int = 512, preserve_formants: bool = True, fmin: float = 70.0,
                 fmax: float = 1000.0):
        if n != 4 * hop:
            raise ValueError("the streaming corrector uses hop = n/4")
        self.rate, self.n, self.hop = rate, n, hop
        self.win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)  # periodic Hann: exact overlap-add
        self.inp = np.zeros(n)
        self.acc = np.zeros(n)
        self.shifter = PhaseLockedShifter(n, hop)
        self.preserve = preserve_formants
        self.fmin, self.fmax = fmin, fmax
        self.set_scale(key, scale, strength, retune)
        self.target = None
        self.state = 0.0  # current correction in cents
        self.held = 0.0
        self.last = {"f0": None, "cents": 0.0}

    def set_scale(self, key: str, scale: str, strength: float = 1.0, retune: float = 0.02):
        self.notes = scale_notes(key, scale)
        self.strength = strength
        self.alpha = 1.0 if retune <= 0 else 1 - np.exp(-(self.hop / self.rate) / retune)

    def push(self, block) -> np.ndarray:
        b = np.asarray(block, float)
        if len(b) != self.hop:
            raise ValueError(f"blocks must be {self.hop} samples")
        self.inp = np.concatenate((self.inp[self.hop:], b))
        f0 = None
        if np.sqrt(np.mean(self.inp ** 2)) > 1e-3:
            f0, _ = P.yin(self.inp, self.rate, fmin=self.fmin, fmax=self.fmax, threshold=0.15)
        if f0 is not None:
            midi = float(tones.freq_to_midi(f0))
            self.target = pick_target(midi, self.notes, self.target)
            self.held = (self.target - midi) * 100.0 * self.strength
        self.state += self.alpha * (self.held - self.state)
        X = np.fft.rfft(self.inp * self.win)
        mag, ph = np.abs(X), np.angle(X)
        env = _envelope(mag[None, :], 40)[0] if self.preserve else 1.0
        Y = self.shifter.frame(mag / env, ph, 2 ** (self.state / 1200.0)) * env
        y = np.fft.irfft(Y, self.n) * self.win / 1.5
        self.acc += y
        out = self.acc[: self.hop].copy()
        self.acc = np.concatenate((self.acc[self.hop:], np.zeros(self.hop)))
        self.last = {"f0": f0, "cents": self.state}
        return out


def scale_notes(key: str = "C", scale: str = "major", lo: int = 24, hi: int = 108) -> np.ndarray:
    root = KEYS[key]
    allowed = {(root + s) % 12 for s in SCALES[scale]}
    return np.array([m for m in range(lo, hi + 1) if m % 12 in allowed], float)


HYSTERESIS = 0.15  # semitones past the midpoint before the target note changes


def pick_target(midi: float, notes: np.ndarray, current: float | None) -> float:
    """Nearest allowed note, but hold the current one until the pitch is clearly nearer another: otherwise a
    singer hovering near the midpoint between two notes (or wobbling across it with vibrato) makes the
    correction flip back and forth between them."""
    target = float(notes[np.argmin(np.abs(notes - midi))])
    if current is not None and target != current and abs(midi - current) < abs(midi - target) + 2 * HYSTERESIS:
        return current
    return target


def correction_ratios(f0, notes, strength: float = 1.0, retune: float = 0.0, frame_time: float = 512 / 48000):
    """Per-frame ratio target/f, smoothed in log-frequency with time constant `retune` seconds.

    Frames without a pitch (NaN) hold the previous correction so the shift doesn't jump at note boundaries.
    """
    f0 = np.asarray(f0, float)
    cents_shift = np.zeros(len(f0))
    held = 0.0
    alpha = 1.0 if retune <= 0 else 1 - np.exp(-frame_time / retune)
    state = 0.0
    current = None
    for m, f in enumerate(f0):
        if np.isfinite(f) and f > 0:
            midi = float(tones.freq_to_midi(f))
            current = pick_target(midi, notes, current)
            held = (current - midi) * 100.0 * strength
        state += alpha * (held - state)
        cents_shift[m] = state
    return 2 ** (cents_shift / 1200.0)


def autotune(x, rate: float, key: str = "C", scale: str = "major", strength: float = 1.0, retune: float = 0.02,
             n: int = 2048, hop: int = 512, preserve_formants: bool = True, fmin: float = 70.0, fmax: float = 1000.0):
    """Pitch-correct a monophonic recording. Returns (output, details for plotting)."""
    x = np.asarray(x, float)
    M = stft(np.zeros(len(x)), n, hop).shape[0]
    # YIN on frames centred where the STFT frames are centred (the STFT pads n samples at the front).
    pad = np.concatenate((np.zeros(n), x, np.zeros(n)))
    f0 = np.full(M, np.nan)
    for m in range(M):
        seg = pad[m * hop: m * hop + n]
        if np.sqrt(np.mean(seg ** 2)) < 1e-3:
            continue
        f, _ = P.yin(seg, rate, fmin=fmin, fmax=fmax, threshold=0.15)
        if f is not None:
            f0[m] = f
    notes = scale_notes(key, scale)
    ratios = correction_ratios(f0, notes, strength, retune, hop / rate)
    y = pitch_shift(x, ratios, n, hop, preserve_formants)
    times = (np.arange(M) * hop + n / 2 - n) / rate
    return y, {"times": times, "f0": f0, "ratios": ratios, "notes": notes}


def off_scale_cents(freqs, notes) -> np.ndarray:
    """Distance of each pitch from the nearest allowed note, in cents (NaN where there's no pitch)."""
    f = np.asarray(freqs, float)
    out = np.full(len(f), np.nan)
    ok = np.isfinite(f) & (f > 0)
    midi = tones.freq_to_midi(f[ok])
    out[ok] = 100.0 * np.min(np.abs(midi[:, None] - notes[None, :]), axis=1)
    return out


def sung_phrase(rate: float, seed: int = 0, seconds: float = 4.0):
    """A synthetic, slightly out-of-tune singer: a glottal-like harmonic source through vowel formants, with
    vibrato and pitch that sits 15–35 cents off each note. Returns (signal, true f0 per sample, notes sung)."""
    rng = np.random.default_rng(seed)
    melody = [60, 62, 64, 65, 67, 64, 62, 60]  # C D E F G E D C
    per = seconds / len(melody)
    t = np.arange(int(seconds * rate)) / rate
    midi = np.zeros(len(t))
    for i, m in enumerate(melody):
        sel = (t >= i * per) & (t < (i + 1) * per)
        off = rng.choice([-1, 1]) * rng.uniform(15, 35) / 100.0
        local = (t[sel] - i * per) / per
        # scoop into the note and drift
        midi[sel] = m + off - 0.6 * np.exp(-local * 12) + 0.08 * np.sin(2 * np.pi * local)
    midi += 0.12 * np.sin(2 * np.pi * 5.5 * t) * np.clip((t % per) / per * 3 - 0.6, 0, 1)  # late vibrato
    f0 = tones.midi_to_freq(midi)
    phase = 2 * np.pi * np.cumsum(f0) / rate
    formants = [(730, 90), (1090, 110), (2440, 160), (3400, 250)]  # vowel "ah"
    y = np.zeros(len(t))
    for h in range(1, 40):
        fh = h * f0
        gain = np.zeros(len(t))
        for fc, bw in formants:
            gain += 1.0 / (1.0 + ((fh - fc) / bw) ** 2)
        gain = (0.3 + gain) / h ** 0.8
        gain[fh > 0.45 * rate] = 0
        y += gain * np.sin(h * phase)
    env = np.ones(len(t))
    for i in range(len(melody)):
        a, b = int(i * per * rate), int((i + 1) * per * rate)
        k = b - a
        env[a:b] = np.minimum(1, np.minimum(np.arange(k) / (0.03 * rate), (k - np.arange(k)) / (0.05 * rate)))
    y = y * env + 0.002 * rng.standard_normal(len(t))
    return 0.7 * y / np.max(np.abs(y)), f0, melody
