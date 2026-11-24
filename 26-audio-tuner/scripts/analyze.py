"""Everything the README and the web page quote: pitch accuracy by string, measured vs theoretical filter
responses, real-time cost per block, and the pitch-correction result. Writes results/metrics.json, figures in
results/, and data/web/metrics.json for the page.

    python scripts/analyze.py
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from tunefx import effects as E  # noqa: E402
from tunefx import filters as F  # noqa: E402
from tunefx import measure as M  # noqa: E402
from tunefx import pitch as P  # noqa: E402
from tunefx import tones as T  # noqa: E402
from tunefx import vocoder as V  # noqa: E402

RATE = 48000
FRAME = 2048
RESULTS = os.path.join(ROOT, "results")
WEB = os.path.join(ROOT, "data", "web")


# ---------------------------------------------------------------------------------------------------------------
# 1. Pitch accuracy by string


def string_trials(trials: int = 60, seed: int = 7):
    """Each trial: one string, plucked somewhere, a little out of tune, with a realistic (illustrative) spread of
    stiffness, a weak fundamental on the wound strings, and background noise 30 dB down. Frames are read early,
    mid and late in the decay."""
    rng = np.random.default_rng(seed)
    rows = []
    methods = ("fft", "autocorrelation", "unbiased", "yin")
    for name, m in T.STRINGS:
        nominal = float(T.midi_to_freq(m))
        wound = m <= 50
        errs = {k: [] for k in methods}
        for t in range(trials):
            detune = rng.uniform(-30, 30)
            f0 = nominal * 2 ** (detune / 1200)
            B = rng.uniform(2e-5, 1.2e-4)
            fund_db = rng.uniform(-24, -6) if wound else rng.uniform(-8, 0)
            x = T.pluck(f0, 1.4, RATE, inharmonicity=B, pluck_at=rng.uniform(0.08, 0.3), fundamental_db=fund_db,
                        decay=rng.uniform(0.8, 2.5), seed=int(rng.integers(1 << 30)))
            sig_rms = np.sqrt(np.mean(x[: RATE // 2] ** 2))
            x = x + sig_rms * 10 ** (-30 / 20) * rng.standard_normal(len(x))
            truth = T.first_partial(f0, B)  # the string's lowest partial: what a strobe tuner locks to
            for at in (0.15, 0.6, 1.1):
                s = int(at * RATE)
                seg = x[s: s + FRAME]
                for k in methods:
                    f, _ = P.detect(seg, RATE, k)
                    errs[k].append(np.nan if f is None else float(T.cents(f, truth)))
        row = {"string": name, "freq": nominal}
        for k in methods:
            e = np.array(errs[k])
            found = np.isfinite(e)
            gross = found & (np.abs(e) > 50)
            fine = found & ~gross
            row[k] = {
                "median_abs": float(np.median(np.abs(e[fine]))) if fine.any() else None,
                "p95_abs": float(np.percentile(np.abs(e[fine]), 95)) if fine.any() else None,
                "octave_errors": float(np.mean(gross)),
                "missed": float(np.mean(~found)),
                "within5": float(np.mean(fine & (np.abs(e) <= 5))),
            }
        rows.append(row)
        print(f"  {name}: " + "  ".join(
            f"{k} {row[k]['median_abs'] if row[k]['median_abs'] is None else round(row[k]['median_abs'], 2)}¢ "
            f"gross {row[k]['octave_errors']:.0%} missed {row[k]['missed']:.0%}" for k in methods))
    return rows


def ideal_strings():
    """The same detectors on clean, perfectly harmonic strings, to separate method error from the string's own
    inharmonicity."""
    out = {}
    for name, m in T.STRINGS:
        f0 = float(T.midi_to_freq(m))
        x = T.pluck(f0, 0.5, RATE, seed=m)[4800:4800 + FRAME]
        out[name] = {k: float(T.cents(P.detect(x, RATE, k)[0], f0)) for k in P.METHODS}
    return out


# ---------------------------------------------------------------------------------------------------------------
# 2. Filters: theory vs measurement


DESIGNS = [
    ("lowpass", 1000.0, 0.7071, 0.0),
    ("highpass", 200.0, 0.7071, 0.0),
    ("peaking", 2000.0, 2.0, 9.0),
    ("lowshelf", 150.0, 0.7071, -6.0),
    ("highshelf", 6000.0, 0.7071, 6.0),
]


def responses():
    f = M.log_freqs(20, 20000, 160)
    out = []
    for kind, f0, q, g in DESIGNS:
        b, a = F.design(kind, f0, RATE, q, g)
        run = lambda x, b=b, a=a: F.lfilter(b, a, x)  # noqa: E731
        theory = F.db(F.freqz(b, a, f, RATE))
        sweep = F.db(M.sweep_response(run, RATE, f))
        noise, coh = M.noise_response(run, RATE, f)
        noise = F.db(noise)
        # Score where the measurement is meaningful: inside the sweep's range with a margin, above −40 dB.
        band = (theory > -40) & (f >= 40) & (f <= 16000)
        zeros, poles = F.poles_zeros(b, a)
        out.append({
            "kind": kind, "f0": f0, "q": q, "gain": g, "b": b.tolist(), "a": a.tolist(),
            "freqs": f.tolist(), "theory": theory.tolist(), "sweep": sweep.tolist(), "noise": noise.tolist(),
            "sweep_err": float(np.max(np.abs(sweep - theory)[band])),
            "noise_err": float(np.max(np.abs(noise - theory)[band])),
            "poles": [[float(p.real), float(p.imag)] for p in poles],
            "zeros": [[float(z.real), float(z.imag)] for z in zeros],
        })
        print(f"  {kind:9s} sweep {out[-1]['sweep_err']:.3f} dB, noise {out[-1]['noise_err']:.3f} dB")
    return out


# ---------------------------------------------------------------------------------------------------------------
# 3. Real-time budget


def timing(fn, reps: int):
    fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps


def realtime():
    rng = np.random.default_rng(0)
    frame = rng.standard_normal(FRAME)
    out = {}
    out["yin_frame_ms"] = 1e3 * timing(lambda: P.yin(frame, RATE), 300)
    out["tuner_hop_budget_ms"] = 1e3 * 1024 / RATE
    eq = E.eq_sections([dict(b, gain=3.0) for b in E.DEFAULT_EQ], RATE)
    bqs = [F.Biquad(b, a) for b, a in eq]
    blk = rng.standard_normal(128)

    def eq_block():
        y = blk
        for q in bqs:
            y = q.process(y)

    out["eq_block_ms"] = 1e3 * timing(eq_block, 2000)
    out["block_budget_ms"] = 1e3 * 128 / RATE
    ir = E.room_ir(RATE, rt60=1.2)
    pc = E.PartitionedConvolver(ir, 256)
    blk2 = rng.standard_normal(256)
    out["reverb_block_ms"] = 1e3 * timing(lambda: pc.process(blk2), 500)
    out["reverb_budget_ms"] = 1e3 * 256 / RATE
    out["reverb_partitions"] = pc.P
    out["reverb_direct_ms"] = 1e3 * timing(lambda: np.convolve(blk2, ir), 20)  # the same block, direct convolution
    sc = V.StreamingCorrector(RATE)
    hop = rng.standard_normal(512) * 0.3
    out["correct_hop_ms"] = 1e3 * timing(lambda: sc.push(hop), 300)
    out["correct_budget_ms"] = 1e3 * 512 / RATE
    out["correct_latency_ms"] = 1e3 * (2048 - 512) / RATE
    x = rng.standard_normal(RATE)
    b, a = eq[1]
    out["biquad_fast_s_per_s"] = timing(lambda: F.lfilter(b, a, x), 20)
    out["biquad_loop_s_per_s"] = timing(lambda: F.lfilter_loop(b, a, x), 2)
    for k, v in out.items():
        print(f"  {k}: {v:.4g}")
    return out


# ---------------------------------------------------------------------------------------------------------------
# 4. Pitch correction


def correction():
    x, true_f0, melody = V.sung_phrase(RATE)
    y, info = V.autotune(x, RATE, "C", "major", strength=1.0, retune=0.02)
    notes = info["notes"]
    t_in, f_in = P.track(x, RATE)
    t_out, f_out = P.track(y, RATE)
    before = V.off_scale_cents(f_in, notes)
    after = V.off_scale_cents(f_out, notes)
    res = {
        "before_median": float(np.nanmedian(before)), "after_median": float(np.nanmedian(after)),
        "before_p90": float(np.nanpercentile(before, 90)), "after_p90": float(np.nanpercentile(after, 90)),
        "times": t_in.tolist(), "f_in": [None if not np.isfinite(v) else float(v) for v in f_in],
        "f_out": [None if not np.isfinite(v) else float(v) for v in f_out],
    }
    print(f"  off-scale median {res['before_median']:.1f}¢ → {res['after_median']:.1f}¢")
    return res, x, y


# ---------------------------------------------------------------------------------------------------------------


def figures(table, resp, corr):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    colors = {"fft": "#b0413e", "autocorrelation": "#c9922e", "unbiased": "#8a7a3a", "yin": "#2f6f8f"}

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    names = [r["string"] for r in table]
    xs = np.arange(len(names))
    for i, k in enumerate(colors):
        off = (i - 1.5) * 0.2
        axes[0].bar(xs + off, [100 * r[k]["octave_errors"] for r in table], 0.19, color=colors[k], label=P.LABELS[k])
        axes[1].bar(xs + off, [r[k]["median_abs"] or 0 for r in table], 0.19, color=colors[k], label=P.LABELS[k])
    for ax, title in zip(axes, ("Gross (octave-type) errors, % of frames", "Median |error| of the rest, cents")):
        ax.set_xticks(xs, names)
        ax.set_title(title, loc="left")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "pitch_accuracy.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(resp), figsize=(14, 3), sharey=True)
    for ax, r in zip(axes, resp):
        f = np.array(r["freqs"])
        ax.semilogx(f, r["theory"], color="#222", lw=1.2, label="transfer function")
        ax.semilogx(f[::4], np.array(r["sweep"])[::4], "o", ms=3, color="#2f6f8f", label="measured, sweep")
        ax.semilogx(f[2::4], np.array(r["noise"])[2::4], "x", ms=3, color="#b0413e", label="measured, noise")
        ax.set_title(f"{r['kind']} {r['f0']:.0f} Hz", loc="left")
        ax.set_ylim(-30, 12)
        ax.set_xlabel("Hz")
    axes[0].set_ylabel("dB")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "response.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.2))
    t = np.array(corr["times"])
    fin = np.array([np.nan if v is None else v for v in corr["f_in"]])
    fout = np.array([np.nan if v is None else v for v in corr["f_out"]])
    for m in V.scale_notes("C", "major", 58, 70):
        ax.axhline(m, color="#ddd", lw=0.8)
    ax.plot(t, T.freq_to_midi(fin), color="#b0413e", lw=1, label="sung")
    ax.plot(t, T.freq_to_midi(fout), color="#2f6f8f", lw=1.4, label="corrected")
    ax.set_ylim(57.5, 68.5)
    ax.set_ylabel("MIDI note")
    ax.set_xlabel("seconds")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "correction.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(WEB, exist_ok=True)
    print("Pitch accuracy by string")
    table = string_trials()
    ideal = ideal_strings()
    print("Filter responses")
    resp = responses()
    print("Real-time cost (CPython)")
    rt = realtime()
    print("Pitch correction")
    corr, _, _ = correction()
    metrics = {"rate": RATE, "frame": FRAME, "strings": table, "ideal": ideal, "responses": resp, "realtime": rt,
               "correction": corr}
    with open(os.path.join(RESULTS, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=1)
    with open(os.path.join(WEB, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, separators=(",", ":"))
    figures(table, resp, corr)
    print("wrote results/ and data/web/metrics.json")


if __name__ == "__main__":
    main()
