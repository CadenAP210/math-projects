"""What the page calls. Audio crosses the worker boundary as base64 float32, everything else as JSON."""

from __future__ import annotations

import base64
import json

import numpy as np

from tunefx import effects as E
from tunefx import filters as F
from tunefx import measure as M
from tunefx import pitch as P
from tunefx import tones as T
from tunefx import vocoder as V


def _dec(b64: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64), dtype="<f4").astype(float)


def _enc(x) -> str:
    return base64.b64encode(np.asarray(x, dtype="<f4").tobytes()).decode("ascii")


def _clip(x, limit: float = 0.98):
    """Scale down only if the signal would clip."""
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    return (x * (limit / peak) if peak > limit else x), peak


def warm() -> dict:
    x = T.pluck(110.0, 0.1, 48000)
    P.yin(x[:2048], 48000)
    F.lfilter(*F.design("peaking", 1000, 48000, 1, 3), x)
    return {"ok": True}


# ---------------------------------------------------------------------------------------------------------------
# Tuner


def pitch(samples: str, rate: float, method: str = "yin", curve: bool = True) -> dict:
    """One frame through one detector, with the curve that detector decided on (for the 'inside the detector'
    plot): YIN's d'(τ), the autocorrelation r(τ), or the magnitude spectrum."""
    x = _dec(samples)
    level = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
    out: dict = {"level": level, "freq": None}
    if level < 3e-4:
        return out
    fmin, fmax = 60.0, 1200.0
    if method == "yin":
        f, ap, (dp, tau) = P.yin(x, rate, fmin=fmin, fmax=fmax, detail=True)
        out["confidence"] = 1.0 - min(1.0, ap)
        if curve:
            lo = int(rate / fmax)
            out["curve"] = {"kind": "lag", "start": lo, "values": dp[lo:].round(4).tolist(), "pick": tau,
                            "threshold": 0.12}
    else:
        f, score = P.detect(x, rate, method, fmin=fmin, fmax=fmax)
        out["confidence"] = float(np.clip(score, 0, 1)) if method != "fft" else 1.0
        if curve and method in ("autocorrelation", "unbiased"):
            xx = x - x.mean()
            n = len(xx)
            size = 1 << int(np.ceil(np.log2(2 * n)))
            X = np.fft.rfft(xx, size)
            r = np.fft.irfft(X * np.conj(X), size)[:n]
            if method == "unbiased":
                r = r * n / (n - np.arange(n))
            r = r / max(r[0], 1e-12)
            lo, hi = int(rate / fmax), int(np.ceil(rate / fmin))
            out["curve"] = {"kind": "lag", "start": lo, "values": r[lo:hi].round(4).tolist(),
                            "pick": None if f is None else rate / f}
        elif curve:
            size = 8192
            spec = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), size))
            hz = rate / size
            hi = int(1400 / hz)
            s = spec[:hi] / max(spec[:hi].max(), 1e-12)
            out["curve"] = {"kind": "freq", "step": hz, "values": s.round(4).tolist(), "pick": f}
    if f is not None:
        out.update(T.nearest_note(f))
        out["freq"] = f
    return out


def tone(midi: float, rate: float, detune: float = 0.0, kind: str = "pluck", weak: bool = False,
         seconds: float = 3.0, seed: int = 0) -> dict:
    f0 = float(T.midi_to_freq(midi)) * 2 ** (detune / 1200)
    if kind == "sine":
        x = T.sine(f0, seconds, rate, amp=0.3)
        fade = int(0.01 * rate)
        x[:fade] *= np.linspace(0, 1, fade)
        x[-fade:] *= np.linspace(1, 0, fade)
    else:
        x = T.pluck(f0, seconds, rate, inharmonicity=5e-5, fundamental_db=-18 if weak else 0.0, decay=1.8,
                    pluck_at=0.13, seed=seed)
    return {"audio": _enc(x), "freq": f0, "first_partial": float(T.first_partial(f0, 0 if kind == "sine" else 5e-5))}


def guitar_check(readings: list) -> dict:
    """Summarise a string the reader plucked: median frequency and spread of the steady readings."""
    f = np.array([r for r in readings if r], float)
    if len(f) < 3:
        return {"ok": False}
    c = T.cents(f, np.median(f))
    keep = np.abs(c) < 50
    med = float(2 ** np.median(np.log2(f[keep])))
    out = T.nearest_note(med)
    out.update({"ok": True, "freq": med, "spread": float(np.std(c[keep])), "n": int(keep.sum())})
    return out


# ---------------------------------------------------------------------------------------------------------------
# Filters


def design(bands: list, rate: float, points: int = 240) -> dict:
    freqs = np.geomspace(20, min(20000, 0.49 * rate), points)
    secs = E.eq_sections(bands, rate)
    each, info = [], []
    total = np.ones(points, complex)
    for (b, a), band in zip(secs, bands):
        h = F.freqz(b, a, freqs, rate)
        total *= h
        each.append(F.db(h).round(3).tolist())
        z, p = F.poles_zeros(b, a)
        info.append({"b": b.tolist(), "a": a.tolist(), "stable": F.is_stable(a),
                     "poles": [[float(v.real), float(v.imag)] for v in p],
                     "zeros": [[float(v.real), float(v.imag)] for v in z]})
    return {"freqs": freqs.round(3).tolist(), "total": F.db(total).round(3).tolist(), "bands": each, "sections": info}


def measure(x: str, y: str, rate: float, bands: list, points: int = 120) -> dict:
    """H1 estimate from what the page fed its audio-thread filter (x) and what came out (y)."""
    xi, yo = _dec(x), _dec(y)
    freqs = np.geomspace(30, min(18000, 0.45 * rate), points)
    f, H, coh = M.welch_h1(xi, yo, rate, 16384)  # 3 Hz bins, so steep low-frequency slopes are resolved
    Hm = np.interp(freqs, f, H.real) + 1j * np.interp(freqs, f, H.imag)
    theory = F.db(F.cascade_freqz(E.eq_sections(bands, rate), freqs, rate))
    meas = F.db(Hm)
    band = (theory > -40) & (freqs >= 50)  # below ~50 Hz even 3 Hz bins smear the steepest slopes
    return {"freqs": freqs.round(3).tolist(), "measured": meas.round(3).tolist(), "theory": theory.round(3).tolist(),
            "max_err": float(np.max(np.abs(meas - theory)[band])), "coherence": float(np.min(np.interp(freqs, f, coh)[band]))}


# ---------------------------------------------------------------------------------------------------------------
# Pedalboard

_IR: dict = {}


def riff(rate: float) -> dict:
    return {"audio": _enc(T.guitar_riff(rate))}


def room(rate: float, width: float = 7.0, depth: float = 5.0, height: float = 3.2, rt60: float = 0.9) -> dict:
    W, D, H = float(width), float(depth), float(height)
    h = E.room_ir(rate, (W, D, H), (0.3 * W, 0.62 * D, 0.5 * H), (0.74 * W, 0.34 * D, 0.44 * H), rt60=rt60)
    _IR["h"], _IR["rate"], _IR["source"] = h, rate, "room"
    return _ir_summary(h, rate)


def recorded_ir(audio: str, rate: float) -> dict:
    h = E.trim_ir(_dec(audio), rate)
    _IR["h"], _IR["rate"], _IR["source"] = h, rate, "recorded"
    return _ir_summary(h, rate)


def _ir_summary(h, rate) -> dict:
    n = 600
    seg = np.abs(h[: len(h) - len(h) % n].reshape(n, -1)).max(axis=1) if len(h) >= n else np.abs(h)
    return {"seconds": len(h) / rate, "rt60": E.rt60_from_ir(h, rate), "envelope": seg.round(4).tolist(),
            "audio": _enc(h * 0.5)}


def echo_info(rate: float, delay: float, feedback: float, damping: float) -> dict:
    """Poles of a short echo (the same loop at a delay of 24 samples) to show the comb in the z-plane, plus the
    response of the real one."""
    p = E.echo_poles(24, feedback, damping, rate)
    D = int(round(delay * rate))
    freqs = np.linspace(20, 2000, 900)
    pl = float(np.exp(-2 * np.pi * damping / rate))
    z1 = np.exp(-2j * np.pi * freqs / rate)
    L = (1 - pl) / (1 - pl * z1)
    H = 1 / (1 - feedback * z1 ** D * L)
    return {"poles": [[float(v.real), float(v.imag)] for v in p], "radius": float(np.max(np.abs(p))),
            "freqs": freqs.round(2).tolist(), "response": F.db(H).round(2).tolist(),
            "spacing": rate / D}


def render(audio: str, rate: float, eq: list | None = None, echo: dict | None = None, reverb: dict | None = None) -> dict:
    x = _dec(audio)
    y = x
    if eq:
        y = E.equalize(y, eq, rate)
    if echo:
        y = E.echo(y, rate, delay=echo["delay"], feedback=echo["feedback"], damping=echo["damping"], mix=echo["mix"],
                   tail=min(4.0, echo["delay"] * 8))
    if reverb and "h" in _IR:
        y = E.reverb(y, _IR["h"], mix=reverb["mix"], rate=rate)
    y, peak = _clip(y)
    return {"audio": _enc(y), "seconds": len(y) / rate, "peak": peak}


# ---------------------------------------------------------------------------------------------------------------
# Pitch correction

_LIVE: dict = {}


def singer(rate: float) -> dict:
    x, _, _ = V.sung_phrase(rate)
    return {"audio": _enc(x)}


def correct(audio: str, rate: float, key: str = "C", scale: str = "major", strength: float = 1.0,
            retune: float = 20.0, formants: bool = True) -> dict:
    x = _dec(audio)
    y, info = V.autotune(x, rate, key, scale, strength, retune / 1000.0, preserve_formants=formants)
    notes = info["notes"]
    _, f_out = P.track(y, rate)
    t_in, f_in = P.track(x, rate)
    before = V.off_scale_cents(f_in, notes)
    after = V.off_scale_cents(f_out, notes)
    y, _ = _clip(y)

    def clean(a):
        return [None if not np.isfinite(v) else round(float(v), 3) for v in a]

    return {"audio": _enc(y), "times": t_in.round(4).tolist(), "f_in": clean(f_in), "f_out": clean(f_out),
            "notes": notes.tolist(), "before": float(np.nanmedian(before)) if np.isfinite(before).any() else None,
            "after": float(np.nanmedian(after)) if np.isfinite(after).any() else None}


def live_start(rate: float, key: str = "C", scale: str = "major", strength: float = 1.0, retune: float = 20.0,
               formants: bool = True) -> dict:
    hop = 512 if rate <= 48000 else 1024
    _LIVE["c"] = V.StreamingCorrector(rate, key, scale, strength, retune / 1000.0, n=4 * hop, hop=hop,
                                      preserve_formants=formants)
    return {"hop": hop, "latency": 3 * hop / rate}


def live_push(block: str) -> dict:
    c = _LIVE.get("c")
    if c is None:
        return {"audio": None}
    y = c.push(_dec(block))
    return {"audio": _enc(np.clip(y, -1, 1)), "f0": c.last["f0"], "cents": c.last["cents"]}


ENDPOINTS = {f.__name__: f for f in (warm, pitch, tone, guitar_check, design, measure, riff, room, recorded_ir,
                                     echo_info, render, singer, correct, live_start, live_push)}


def dispatch(fn: str, args_json: str) -> str:
    return json.dumps(ENDPOINTS[fn](**json.loads(args_json)))
