"""Measure everything the README reports and write results/ and the web page's data/.

1. Bit error rate against Eb/N0 on the Gaussian channel for uncoded BPSK, Reed–Solomon (255, 223) with
   hard decisions, a (3, 6) LDPC code of length 1008 with belief propagation, and a length-1024 polar code
   with successive cancellation, next to the Shannon limits.
2. How much of a QR symbol each error-correction level survives: a disc of ink dropped on random spots.
3. The photo reader on simulated photographs at increasing viewing angles, against OpenCV's reader.

About three minutes on a laptop. Needs numpy and matplotlib; OpenCV is optional.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from codes import channel, ldpc, polar, qr, reader, rs, synth  # noqa: E402

RESULTS = ROOT / "results"
DATA = ROOT / "data"


def ber_curves(rng: np.random.Generator) -> dict:
    """Each coded point is [Eb/N0, BER, bits sent, frames in error]. Simulation stops at a point once it
    has seen enough failed frames to trust the estimate, or at a bit budget."""
    out: dict = {"uncoded": [], "rs": [], "ldpc": [], "polar": []}
    for eb in np.arange(0, 10.01, 0.25):
        out["uncoded"].append([float(eb), channel.uncoded_ber(eb)])

    # Reed–Solomon (255, 223): bits are sent as BPSK, sliced to bytes, decoded with no soft information.
    nsym, k = 32, 223
    for eb in np.arange(3.0, 7.01, 0.5):
        p = channel.bit_flip_probability(eb, k / 255)
        errors = bits = bad = 0
        while bits < 1.2e7 and bad < 30:
            msg = rng.integers(0, 256, k).tolist()
            word = rs.encode(msg, nsym)
            flips = rng.random((255, 8)) < p
            noise = (flips * (1 << np.arange(7, -1, -1))).sum(1)
            received = [w ^ int(e) for w, e in zip(word, noise)]
            try:
                got = rs.decode(received, nsym).message
            except rs.DecodeError:
                got = received[:k]  # a failed decode passes the systematic bytes through as received
            wrong = sum(bin(a ^ b).count("1") for a, b in zip(got, msg))
            errors += wrong
            bad += wrong > 0
            bits += 8 * k
        out["rs"].append([float(eb), errors / bits, bits, bad])
        if bad < 5:
            break

    code = ldpc.make(1008, seed=0)
    for eb in np.arange(0.5, 3.01, 0.25):
        errors = bits = bad = 0
        while bits < 3e6 and bad < 40:
            msg = rng.integers(0, 2, (200, code.k))
            hard, _ = ldpc.decode(code, ldpc.bpsk_awgn(ldpc.encode(code, msg), eb, code.rate, rng))
            wrong = hard[:, code.info] != msg
            errors += int(wrong.sum())
            bad += int(wrong.any(1).sum())
            bits += msg.size
        out["ldpc"].append([float(eb), errors / bits, bits, bad])
        if bad < 5:
            break

    pc = polar.make(1024, 512, design_snr_db=2.5)
    for eb in np.arange(0.5, 4.51, 0.25):
        errors = bits = bad = 0
        while bits < 2e7 and bad < 40:
            msg = rng.integers(0, 2, (1000, pc.K)).astype(np.uint8)
            wrong = polar.decode(pc, ldpc.bpsk_awgn(polar.encode(pc, msg), eb, pc.rate, rng)) != msg
            errors += int(wrong.sum())
            bad += int(wrong.any(1).sum())
            bits += msg.size
        out["polar"].append([float(eb), errors / bits, bits, bad])
        if bad < 5:
            break
    out["limits"] = {
        "shannon_half": channel.shannon_limit_db(0.5),
        "bpsk_half": channel.bpsk_limit_db(0.5),
        "bpsk_rs": channel.bpsk_limit_db(223 / 255),
    }
    return out


def trusted(curve):
    """Points backed by at least five failed frames; fewer than that is too noisy to plot."""
    return [(e, b) for e, b, *rest in curve if b > 0 and (not rest or rest[1] >= 5)]


def crossing(curve, target=1e-5):
    """Eb/N0 where a BER curve falls through the target, by log-linear interpolation between trusted
    points, or, when the curve stops above it, a straight-line fit of log BER over the last three trusted
    points (two points alone can be nearly level by chance). Returns (dB, extrapolated)."""
    pts = trusted(curve) if len(curve[0]) > 2 else [(e, b) for e, b in curve]
    for (e0, b0), (e1, b1) in zip(pts, pts[1:]):
        if b0 >= target > b1:
            t = (np.log10(b0) - np.log10(target)) / (np.log10(b0) - np.log10(b1))
            return round(float(e0 + t * (e1 - e0)), 2), False
    e, b = np.array(pts[-3:]).T
    slope, intercept = np.polyfit(e, np.log10(b), 1)
    return round(float((np.log10(target) - intercept) / slope), 2), True


def damage_study(rng: random.Random) -> dict:
    """Ink a disc of modules dark at a random spot clear of the finders; does the symbol still decode?"""
    version = 5
    n = qr.size_of(version)
    grid = qr.Grid(version)
    data = [(r, c) for r in range(n) for c in range(n) if not grid.fixed[r][c]]
    out = {}
    for level in "LMQH":
        sym = qr.encode("https://example.org/" + "x" * 20, level, version=version)
        row = []
        for frac in np.arange(0.0, 0.42, 0.02):
            ok = 0
            trials = 60
            radius = np.sqrt(frac * n * n / np.pi)
            for _ in range(trials):
                cy, cx = rng.uniform(9, n - 9), rng.uniform(9, n - 9)
                mods = [r[:] for r in sym.modules]
                for r, c in data:
                    if (r + 0.5 - cy) ** 2 + (c + 0.5 - cx) ** 2 < radius**2:
                        mods[r][c] = True
                try:
                    ok += qr.decode_modules(mods).text == sym_text(sym)
                except Exception:
                    pass
            row.append([float(frac), ok / trials])
        out[level] = row
    return out


def sym_text(sym) -> bytes:
    return qr.decode_modules(sym.modules).text


def reader_study(rng: np.random.Generator) -> dict:
    try:
        import cv2
        detector = cv2.QRCodeDetector()
    except ImportError:
        detector = None
    words = random.Random(4)
    out = {}
    for tilt in (0.0, 0.1, 0.2, 0.3):
        for stained in (False, True):
            ours = theirs = 0
            times = []
            trials = 40
            for i in range(trials):
                v = 1 + i % 10
                level = "LMQH"[i % 4]
                room = qr.data_capacity(v, level) - 3
                text = "".join(words.choice("abcdefghjkmnpqrstuvwxyz0123456789") for _ in range(words.randint(room // 2, room)))
                sym = qr.encode(text, level, version=v)
                corners = synth.corners_for(rng, 480, rng.uniform(0, 360), tilt)
                dmg = synth.stain(480, corners.mean(0) + rng.normal(0, 25, 2), 42, 0.85) if stained else None
                img = synth.photograph(sym.modules, corners, rng=rng, damage=dmg)
                t0 = time.perf_counter()
                try:
                    ours += reader.read(img)[0].text.decode() == text
                except Exception:
                    pass
                times.append(time.perf_counter() - t0)
                if detector is not None:
                    theirs += detector.detectAndDecode(img.astype(np.uint8))[0] == text
            out[f"{tilt}{'-stain' if stained else ''}"] = {
                "tilt": tilt, "stain": stained, "ours": ours / trials,
                "opencv": theirs / trials if detector is not None else None,
                "ms": 1000 * float(np.median(times)),
            }
    return out


def plot(ber: dict, damage: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, paper = "#1d2a3a", "#fbf8f1"
    colours = {"uncoded": "#8a8f98", "rs": "#b4562b", "ldpc": "#2b6cb0", "polar": "#3b8c5a"}
    labels = {"uncoded": "Uncoded BPSK", "rs": "Reed–Solomon (255, 223), hard decisions",
              "ldpc": "LDPC (3, 6), n = 1008, belief propagation", "polar": "Polar, N = 1024, successive cancellation"}
    fig, ax = plt.subplots(figsize=(8, 5.2), facecolor=paper)
    ax.set_facecolor(paper)
    for key in ("uncoded", "rs", "ldpc", "polar"):
        pts = trusted(ber[key])
        ax.semilogy(*zip(*pts), "-" if key == "uncoded" else "o-", color=colours[key], lw=2, ms=4, label=labels[key])
    lim = ber["limits"]
    ax.axvline(lim["shannon_half"], color=ink, lw=1, ls=":")
    ax.axvline(lim["bpsk_half"], color=ink, lw=1, ls="--")
    ax.text(lim["shannon_half"] - 0.1, 1.5e-6, "Shannon limit at rate ½", rotation=90, color=ink, fontsize=8, va="bottom", ha="right")
    ax.text(lim["bpsk_half"] + 0.1, 1.5e-6, "the same with ±1 inputs", rotation=90, color=ink, fontsize=8, va="bottom")
    ax.set_xlim(-0.5, 10)
    ax.set_ylim(1e-6, 0.5)
    ax.set_xlabel("Eb/N0 (dB): energy per information bit over noise density")
    ax.set_ylabel("Bit error rate")
    ax.grid(True, which="both", color="#d8d2c4", lw=0.5)
    for s in ax.spines.values():
        s.set_color("#b9b1a0")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(RESULTS / "ber_curves.png", dpi=160, facecolor=paper)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=paper)
    ax.set_facecolor(paper)
    for level, colour in zip("LMQH", ("#b4562b", "#c8962e", "#3b8c5a", "#2b6cb0")):
        ax.plot(*zip(*[(100 * f, 100 * s) for f, s in damage[level]]), "o-", color=colour, lw=2, ms=3.5, label=f"Level {level}")
    ax.set_xlabel("Area of the symbol under a disc of ink (%)")
    ax.set_ylabel("Symbols still read (%)")
    ax.grid(True, color="#d8d2c4", lw=0.5)
    for s in ax.spines.values():
        s.set_color("#b9b1a0")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "qr_damage.png", dpi=160, facecolor=paper)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    if "--replot" in sys.argv:  # redo plots and metrics from the saved measurements, no simulation
        saved = json.loads((DATA / "curves.json").read_text())
        ber, damage = saved["ber"], saved["damage"]
        photos = json.loads((RESULTS / "metrics.json").read_text())["reader"]
    else:
        t0 = time.time()
        ber = ber_curves(np.random.default_rng(1))
        print(f"BER curves in {time.time() - t0:.0f} s")
        t0 = time.time()
        damage = damage_study(random.Random(2))
        print(f"damage study in {time.time() - t0:.0f} s")
        t0 = time.time()
        photos = reader_study(np.random.default_rng(3))
        print(f"reader study in {time.time() - t0:.0f} s")
    plot(ber, damage)

    def survives(level, threshold=0.9):
        last = 0.0
        for f, s in damage[level]:
            if s < threshold:
                break
            last = f
        return last

    metrics = {
        "ber_1e-5_db": {k: dict(zip(("db", "extrapolated"), crossing(ber[k]))) for k in ("uncoded", "rs", "ldpc", "polar")},
        "limits_db": ber["limits"],
        "qr_area_survived_90pct": {lv: survives(lv) for lv in "LMQH"},
        "reader": photos,
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (DATA / "curves.json").write_text(json.dumps({"ber": ber, "damage": damage}))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
