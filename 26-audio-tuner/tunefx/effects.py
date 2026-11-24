"""Effects: a parametric equaliser, an echo, and convolution reverb.

Equaliser. A cascade of biquads: low shelf, three peaking bands, high shelf. A cascade multiplies transfer
functions, so on a dB scale the bands add.

Echo. A delay line with feedback, and a one-pole low-pass inside the loop so each repeat is darker than the last
(as on a tape echo):
    y[n] = x[n] + g · w[n − D],   w = LP(y)
Its transfer function is Y/X = 1 / (1 − g·z^{−D}·L(z)). Without the low-pass the D poles sit evenly round the
circle at radius g^{1/D}: a comb, peaks every rate/D Hz, each echo g times the last. |L(e^{jω})| ≤ 1, so |g| < 1
keeps every pole inside the circle and the echo stable. Because y[n] only looks back D samples, a whole chunk of D
samples can be computed at once from the chunk before it, so the effect vectorises.

Reverb. Convolution with a room's impulse response h: y = h * x. Direct convolution costs len(h) multiplies per
sample (a 2-second room at 48 kHz: 96 000 per sample). By the convolution theorem, DFT(h ⊛ x) = DFT(h)·DFT(x)
for circular convolution, and zero-padding to at least len(x) + len(h) − 1 makes circular equal linear.
Overlap-add cuts x into blocks of B samples, convolves each with h by FFT, and adds the overlapping tails.

For live use the latency must be one short block, but an FFT long enough for all of h would make each block
expensive. Uniformly partitioned convolution splits h into P pieces of length B too: output block k is
Σ_p X_{k−p}·H_p in the frequency domain, where X_{k−p} are the spectra of the last P input blocks (a
"frequency-domain delay line"). Each block then costs one forward FFT, one inverse FFT and P complex
multiply-adds, with B samples of latency (overlap-save keeps the valid half of each 2B-point inverse FFT).
"""

from __future__ import annotations

import numpy as np

from . import filters as F


# ---------------------------------------------------------------------------------------------------------------
# Equaliser

DEFAULT_EQ = [
    {"kind": "lowshelf", "freq": 120.0, "gain": 0.0, "q": 0.7071},
    {"kind": "peaking", "freq": 400.0, "gain": 0.0, "q": 1.0},
    {"kind": "peaking", "freq": 1500.0, "gain": 0.0, "q": 1.0},
    {"kind": "peaking", "freq": 4000.0, "gain": 0.0, "q": 1.0},
    {"kind": "highshelf", "freq": 8000.0, "gain": 0.0, "q": 0.7071},
]


def eq_sections(bands, rate: float):
    out = []
    for band in bands:
        f = float(np.clip(band["freq"], 10.0, 0.49 * rate))
        out.append(F.design(band["kind"], f, rate, band.get("q", 0.7071), band.get("gain", 0.0)))
    return out


def equalize(x, bands, rate: float):
    return F.sosfilt(eq_sections(bands, rate), x)


# ---------------------------------------------------------------------------------------------------------------
# Echo


def echo(x, rate: float, delay: float = 0.32, feedback: float = 0.45, damping: float = 3500.0, mix: float = 0.6,
         tail: float = 0.0):
    """Feedback echo with a darkening low-pass in the loop. `tail` seconds of silence are appended so the repeats
    can ring out. Returns dry + mix·echoes: mix = 1 gives the full feedback loop, 0 the dry signal."""
    if not abs(feedback) < 1:
        raise ValueError("feedback must be below 1 in magnitude, or the echo grows without bound")
    x = np.concatenate((np.asarray(x, float), np.zeros(int(tail * rate))))
    D = max(1, int(round(delay * rate)))
    b, a = F.onepole_lowpass(damping, rate)
    lp = F.Biquad(b, a, block=128)
    y = np.empty_like(x)
    prev_w = np.zeros(D)  # w over the previous D samples
    for s in range(0, len(x), D):
        chunk = x[s: s + D]
        yc = chunk + feedback * prev_w[: len(chunk)]
        y[s: s + len(chunk)] = yc
        prev_w = lp.process(yc)
        if len(prev_w) < D:
            prev_w = np.concatenate((prev_w, np.zeros(D - len(prev_w))))
    wet = y - x
    return x + mix * wet


def echo_loop(x, rate: float, delay: float, feedback: float, damping: float):
    """Per-sample reference for the echo's wet+dry signal y (no mix), used in tests."""
    D = max(1, int(round(delay * rate)))
    p = float(np.exp(-2 * np.pi * damping / rate))
    y = np.zeros(len(x))
    w = np.zeros(len(x))
    wl = 0.0
    for n in range(len(x)):
        y[n] = x[n] + feedback * (w[n - D] if n >= D else 0.0)
        wl = (1 - p) * y[n] + p * wl
        w[n] = wl
    return y


def echo_poles(delay_samples: int, feedback: float, damping: float, rate: float):
    """Poles of 1 / (1 − g z^{−D} L(z)) with L(z) = (1 − p)/(1 − p z⁻¹): roots of z^{D+1} − p z^D − g(1 − p)."""
    p = float(np.exp(-2 * np.pi * damping / rate))
    D = int(delay_samples)
    coeffs = np.zeros(D + 2)
    coeffs[0] = 1.0
    coeffs[1] = -p
    coeffs[-1] = -feedback * (1 - p)
    return np.roots(coeffs)


# ---------------------------------------------------------------------------------------------------------------
# Convolution


def _next_pow2(n: int) -> int:
    return 1 << max(0, int(np.ceil(np.log2(max(1, n)))))


def ola_convolve(x, h, block: int | None = None) -> np.ndarray:
    """Linear convolution by FFT overlap-add. Output length len(x) + len(h) − 1.

    With block=None the block is about as long as h, which minimises the FFT work per output sample.
    """
    x = np.asarray(x, float)
    h = np.asarray(h, float)
    if block is None:
        block = _next_pow2(max(256, len(h)))
    n_fft = _next_pow2(block + len(h) - 1)
    H = np.fft.rfft(h, n_fft)
    out = np.zeros(len(x) + len(h) - 1)
    starts = np.arange(0, len(x), block)
    # All blocks' spectra in one batched FFT, then each block's (block + len(h) − 1)-sample result is added in.
    X = np.zeros((len(starts), block))
    for i, s in enumerate(starts):
        seg = x[s: s + block]
        X[i, : len(seg)] = seg
    Y = np.fft.irfft(np.fft.rfft(X, n_fft, axis=1) * H, n_fft, axis=1)
    span = block + len(h) - 1
    for i, s in enumerate(starts):
        m = min(span, len(out) - s)
        out[s: s + m] += Y[i, :m]
    return out


class PartitionedConvolver:
    """Uniformly partitioned overlap-save convolution: feed blocks of `block` samples, get blocks back.

    Latency is one block; each call costs one rfft, one irfft of size 2·block, and P = ⌈len(h)/block⌉ spectral
    multiply-adds.
    """

    def __init__(self, h, block: int = 256):
        h = np.asarray(h, float)
        self.B = block
        self.P = max(1, -(-len(h) // block))
        parts = np.zeros((self.P, block))
        parts.reshape(-1)[: len(h)] = h
        self.H = np.fft.rfft(parts, 2 * block, axis=1)  # P × (B + 1)
        self.fdl = np.zeros_like(self.H)  # spectra of the last P input windows, newest first
        self.prev = np.zeros(block)

    def process(self, block) -> np.ndarray:
        x = np.asarray(block, float)
        if len(x) != self.B:
            raise ValueError(f"blocks must be {self.B} samples")
        window = np.concatenate((self.prev, x))  # overlap-save: the last 2B input samples
        self.prev = x
        self.fdl = np.roll(self.fdl, 1, axis=0)
        self.fdl[0] = np.fft.rfft(window)
        acc = np.einsum("pk,pk->k", self.fdl, self.H)
        return np.fft.irfft(acc, 2 * self.B)[self.B:]  # the first half is circular wrap-around; discard it

    def run(self, x) -> np.ndarray:
        """Stream a whole signal through, block by block (the output is delayed by nothing: block k of the output
        corresponds to block k of the input), and keep going until the tail has rung out."""
        x = np.asarray(x, float)
        total = len(x) + self.P * self.B
        blocks = -(-total // self.B)
        padded = np.zeros(blocks * self.B)
        padded[: len(x)] = x
        out = np.concatenate([self.process(padded[k * self.B:(k + 1) * self.B]) for k in range(blocks)])
        return out[: len(x) + self.P * self.B]


def reverb(x, ir, mix: float = 0.3, predelay: float = 0.0, rate: float = 48000.0):
    """Convolution reverb: dry·(1 − mix) + (IR * x)·mix, the wet signal scaled to the dry's loudness."""
    x = np.asarray(x, float)
    ir = np.asarray(ir, float)
    if predelay > 0:
        ir = np.concatenate((np.zeros(int(predelay * rate)), ir))
    wet = ola_convolve(x, ir)
    dry = np.concatenate((x, np.zeros(len(wet) - len(x))))
    rms_dry = np.sqrt(np.mean(x ** 2)) + 1e-12
    rms_wet = np.sqrt(np.mean(wet[: len(x)] ** 2)) + 1e-12
    return (1 - mix) * dry + mix * wet * (rms_dry / rms_wet)


# ---------------------------------------------------------------------------------------------------------------
# A room to record an impulse response from


def room_ir(
    rate: float,
    size=(7.0, 5.0, 3.2),
    source=(2.0, 3.1, 1.6),
    listener=(5.2, 1.7, 1.4),
    rt60: float = 0.9,
    early: float = 0.12,
    seed: int = 0,
) -> np.ndarray:
    """Impulse response of a shoebox room: exact image sources for the early part, a decaying noise tail after.

    Image-source method (Allen & Berkley, 1979): reflecting the source in a wall gives a virtual source whose
    straight-line path to the listener is the reflected path. On each axis the images sit at 2nL ± s, having hit
    the walls |2n| or |2n − 1| times. Each arrives after distance/c seconds with amplitude β^(reflections)/(4πr),
    where the wall reflection coefficient β = √(1 − α) and α comes from Sabine's formula RT60 = 0.161·V/(S·α).

    After `early` seconds the images get too dense to matter individually, so the tail is Gaussian noise with the
    same energy decay (−60 dB in rt60 seconds) and a high-frequency roll-off that grows with time.
    """
    c = 343.0
    L = np.asarray(size, float)
    s = np.asarray(source, float)
    r = np.asarray(listener, float)
    V = float(np.prod(L))
    S = 2 * (L[0] * L[1] + L[0] * L[2] + L[1] * L[2])
    alpha = float(np.clip(0.161 * V / (S * rt60), 0.01, 0.99))
    beta = np.sqrt(1 - alpha)

    n_max = int(np.ceil(early * c / (2 * L.min()))) + 1
    ns = np.arange(-n_max, n_max + 1)
    coords, refl = [], []
    for axis in range(3):
        c_axis = np.concatenate((2 * ns * L[axis] + s[axis], 2 * ns * L[axis] - s[axis]))
        r_axis = np.concatenate((np.abs(2 * ns), np.abs(2 * ns - 1)))
        coords.append(c_axis)
        refl.append(r_axis)
    X, Y, Z = np.meshgrid(coords[0], coords[1], coords[2], indexing="ij")
    RX, RY, RZ = np.meshgrid(refl[0], refl[1], refl[2], indexing="ij")
    dist = np.sqrt((X - r[0]) ** 2 + (Y - r[1]) ** 2 + (Z - r[2]) ** 2).ravel()
    k = (RX + RY + RZ).ravel()
    t = dist / c
    keep = t < early
    dist, k, t = dist[keep], k[keep], t[keep]
    amp = beta ** k / (4 * np.pi * np.maximum(dist, 0.1))

    length = int((early + rt60 * 1.2) * rate)
    h = np.zeros(length)
    # Fractional delays: split each arrival between the two nearest samples (linear interpolation).
    pos = t * rate
    i0 = np.floor(pos).astype(int)
    frac = pos - i0
    np.add.at(h, i0, amp * (1 - frac))
    np.add.at(h, np.minimum(i0 + 1, length - 1), amp * frac)

    # Late tail: noise whose energy envelope continues the early part's decay rate.
    rng = np.random.default_rng(seed)
    tt = np.arange(length) / rate
    env = np.exp(-6.91 * tt / rt60)  # amplitude −60 dB at rt60
    tail = rng.standard_normal(length) * env
    # Darken over time: blend towards a low-passed copy as the tail ages.
    b, a = F.onepole_lowpass(2500.0, rate)
    dark = F.lfilter(b, a, tail)
    blend = np.clip(tt / rt60, 0, 1)
    tail = (1 - blend) * tail + blend * dark * 2.0
    start = int(early * 0.6 * rate)
    ramp = np.clip((np.arange(length) - start) / (early * 0.4 * rate), 0, 1)
    # Match the tail's level to the early reflections around the hand-over.
    win = slice(int(early * 0.5 * rate), int(early * rate))
    early_rms = np.sqrt(np.mean(h[win] ** 2)) + 1e-12
    tail_rms = np.sqrt(np.mean(tail[win] ** 2)) + 1e-12
    h = h + ramp * tail * early_rms / tail_rms
    return h / np.max(np.abs(h))


def trim_ir(ir, rate: float, floor_db: float = -60.0, max_seconds: float = 3.0) -> np.ndarray:
    """Clean up a recorded impulse response (a clap, a balloon): start at the onset, end where it falls into the
    noise floor, fade the last 10 % so it doesn't click, normalise."""
    h = np.asarray(ir, float)
    if not np.any(h):
        raise ValueError("the recording is silent")
    peak = np.max(np.abs(h))
    onset = int(np.argmax(np.abs(h) > 0.3 * peak))
    onset = max(0, onset - int(0.002 * rate))
    h = h[onset: onset + int(max_seconds * rate)]
    # Energy decay curve (Schroeder backward integration): where the remaining energy falls below the floor.
    edc = np.cumsum((h ** 2)[::-1])[::-1]
    edc_db = 10 * np.log10(edc / edc[0] + 1e-30)
    end = int(np.argmax(edc_db < floor_db)) or len(h)
    h = h[: max(end, int(0.05 * rate))]
    fade = max(1, len(h) // 10)
    h[-fade:] *= np.linspace(1, 0, fade)
    return h / np.max(np.abs(h))


def rt60_from_ir(ir, rate: float) -> float:
    """Reverberation time from the Schroeder decay curve, fitted between −5 and −25 dB (T20) and extrapolated."""
    h = np.asarray(ir, float)
    edc = np.cumsum((h ** 2)[::-1])[::-1]
    edc_db = 10 * np.log10(edc / edc[0] + 1e-30)
    t = np.arange(len(h)) / rate
    sel = (edc_db <= -5) & (edc_db >= -25)
    if sel.sum() < 10:
        return float("nan")
    slope, _ = np.polyfit(t[sel], edc_db[sel], 1)
    return float(-60.0 / slope)
