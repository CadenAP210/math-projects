"""Attack cost against curve size, plus the figures and numbers in the README.

Generates prime-order toy curves of 16 to 40 bits (saved to data/toy_curves.json for the web page),
breaks a random key on each by baby-step giant-step and by Pollard's rho, and fits how the cost grows.
"""

from __future__ import annotations

import hashlib
import json
import random
import statistics
import sys
import time
from math import log2, pi, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ecc import ecdsa  # noqa: E402
from ecc.attacks import bsgs, pollard_rho, recover_from_reused_nonce, toy_curve  # noqa: E402
from ecc.curve import SECP256K1, mul  # noqa: E402

BITS = list(range(16, 41, 2))


def trials_for(bits: int) -> int:
    return 12 if bits <= 30 else 6 if bits <= 36 else 3


def fit_slope(xs, ys):
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def main() -> None:
    rng = random.Random(20261119)
    curves, rows = [], []
    for bits in BITS:
        C = toy_curve(bits, rng)
        curves.append({"bits": bits, "p": C.p, "a": C.a, "b": C.b, "G": list(C.G), "n": C.n})
        rho_ops, rho_s, bs_ops, bs_s = [], [], [], []
        for _ in range(trials_for(bits)):
            k = rng.randrange(1, C.n)
            Q = mul(C, k, C.G)
            r = pollard_rho(C, C.G, Q, rng)
            assert r.k == k
            rho_ops.append(r.ops)
            rho_s.append(r.seconds)
        for _ in range(min(3, trials_for(bits))):
            k = rng.randrange(1, C.n)
            b = bsgs(C, C.G, mul(C, k, C.G))
            assert b.k == k
            bs_ops.append(b.ops)
            bs_s.append(b.seconds)
        row = {"bits": bits, "n": C.n, "trials": len(rho_ops),
               "rho_ops": statistics.fmean(rho_ops), "rho_seconds": statistics.fmean(rho_s),
               "rho_ops_all": rho_ops,
               "bsgs_ops": statistics.fmean(bs_ops), "bsgs_seconds": statistics.fmean(bs_s)}
        rows.append(row)
        print(f"{bits:2d} bits  rho {row['rho_ops']:>11,.0f} ops {row['rho_seconds']:6.2f} s   "
              f"bsgs {row['bsgs_ops']:>10,.0f} ops {row['bsgs_seconds']:6.2f} s")

    logn = [log2(r["n"]) for r in rows]
    fits = {
        "rho_ops": fit_slope(logn, [log2(r["rho_ops"]) for r in rows]),
        "rho_seconds": fit_slope(logn[4:], [log2(r["rho_seconds"]) for r in rows[4:]]),
        "bsgs_ops": fit_slope(logn, [log2(r["bsgs_ops"]) for r in rows]),
        "bsgs_seconds": fit_slope(logn[4:], [log2(r["bsgs_seconds"]) for r in rows[4:]]),
    }
    ratio = statistics.fmean(r["rho_ops"] / sqrt(pi * r["n"] / 2) for r in rows)
    # Extrapolate the 40-bit rate to secp256k1's 256-bit group.
    last = rows[-1]
    rate = last["rho_ops"] / last["rho_seconds"]
    years_256 = sqrt(pi * SECP256K1.n / 2) / rate / 3.156e7

    # Nonce reuse on the real curve.
    d, Q = ecdsa.keypair(SECP256K1, 0x5EC12E7_C0DE)
    z1, z2 = (hashlib.sha256(m).digest() for m in (b"pay alice 1 BTC", b"pay bob 2 BTC"))
    k = 0x1F2E3D4C5B6A
    s1, s2 = ecdsa.sign(SECP256K1, d, z1, k=k), ecdsa.sign(SECP256K1, d, z2, k=k)
    t0 = time.perf_counter()
    found, _ = recover_from_reused_nonce(SECP256K1.n, ecdsa.hash_to_int(z1, SECP256K1.n), s1,
                                         ecdsa.hash_to_int(z2, SECP256K1.n), s2)
    nonce_us = (time.perf_counter() - t0) * 1e6
    assert found == d

    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "toy_curves.json").write_text(json.dumps(curves, indent=1))
    (ROOT / "results").mkdir(exist_ok=True)
    metrics = {"attacks": rows, "slopes": fits, "rho_over_sqrt_pi_n_over_2": ratio,
               "rho_ops_per_second_40bit": rate, "years_for_secp256k1_at_this_rate": years_256,
               "nonce_reuse_recovery_microseconds": nonce_us}
    (ROOT / "results" / "metrics.json").write_text(json.dumps(metrics, indent=1, default=str))
    print(json.dumps(fits, indent=1), f"rho/√(πn/2) = {ratio:.2f}", f"secp256k1: {years_256:.2e} years")
    plot(rows, fits)


def plot(rows, fits) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, paper, accent, soft = "#0f2f57", "#f1f5f9", "#c2410c", "#5b7290"
    plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.edgecolor": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "text.color": ink})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=paper)
    n = [r["n"] for r in rows]
    for ax in (ax1, ax2):
        ax.set_facecolor(paper)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.grid(True, color="#cbd5e1", lw=0.6)
        ax.set_xlabel("group order n")
    ax1.plot(n, [sqrt(pi * x / 2) for x in n], color=soft, lw=1, ls="--", label="√(πn/2), the birthday bound")
    for r in rows:
        ax1.scatter([r["n"]] * len(r["rho_ops_all"]), r["rho_ops_all"], s=6, color=ink, alpha=0.25, lw=0)
    ax1.plot(n, [r["rho_ops"] for r in rows], "o-", color=ink, ms=4, label=f"Pollard rho (slope {fits['rho_ops']:.3f})")
    ax1.plot(n, [r["bsgs_ops"] for r in rows], "s-", color=accent, ms=4, label=f"baby-step giant-step ({fits['bsgs_ops']:.3f})")
    ax1.set_ylabel("group operations to recover the key")
    ax1.legend(frameon=False, fontsize=8.5)
    ax1.set_title("Work grows like √n", loc="left")
    ax2.plot(n, [r["rho_seconds"] for r in rows], "o-", color=ink, ms=4, label=f"Pollard rho ({fits['rho_seconds']:.2f})")
    ax2.plot(n, [r["bsgs_seconds"] for r in rows], "s-", color=accent, ms=4, label=f"baby-step giant-step ({fits['bsgs_seconds']:.2f})")
    ax2.set_ylabel("seconds (CPython, one core)")
    ax2.legend(frameon=False, fontsize=8.5)
    ax2.set_title("So does wall-clock time", loc="left")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "attack_scaling.png", dpi=160, facecolor=paper)


if __name__ == "__main__":
    main()
