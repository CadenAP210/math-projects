"""Every number in the README: failure rate vs noise, LLL checks and timing, attack success vs dimension,
NTT speed, ML-KEM sizes, timings and failure probabilities, and the extrapolation to real parameters.

Writes results/metrics.json, data/web/metrics.json and results/*.png. Takes a few minutes (the attack sweep)."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lattice import attack, kyber, regev  # noqa: E402
from lattice.failure import coefficient_law, failure_probability  # noqa: E402
from lattice.lll import is_lll_reduced, lll, lll_exact, lll_integer, root_hermite_factor  # noqa: E402
from lattice.ntt import NTT, schoolbook  # noqa: E402

QUICK = "--quick" in sys.argv
rng = np.random.default_rng(2025)


def timed(fn, reps=1):
    t = time.perf_counter()
    for _ in range(reps):
        out = fn()
    return out, (time.perf_counter() - t) / reps


def failure_curve():
    base = regev.Params(n=64, m=256, q=3329)
    rows = []
    for sigma in [4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 40, 48, 56, 64]:
        p = regev.Params(base.n, base.m, base.q, sigma)
        exact = regev.failure_rate(p)
        sim = regev.simulate(p, 60 if QUICK else 400, 250, rng) if sigma >= 16 else {"rate": 0.0, "stderr": 0.0, "total": 0}
        rows.append({"sigma": sigma, "exact": exact, "normal": regev.failure_rate_normal(p), "bound": regev.tail_bound(p),
                     "measured": sim["rate"], "stderr": sim["stderr"], "bits": sim["total"]})
        print(f"  σ={sigma:3}: exact {exact:.2e}  measured {sim['rate']:.2e} ± {sim['stderr']:.1e}")
    guaranteed = regev.max_sigma_guaranteed(base.m, base.q)
    lo, hi = regev.window(base.q)
    return {"n": base.n, "m": base.m, "q": base.q, "rows": rows, "guaranteed_sigma": guaranteed,
            "window": [lo, hi], "guaranteed_B": int(math.ceil(12 * guaranteed))}


def lll_checks():
    trials, ok = 0, 0
    for _ in range(50 if QUICK else 200):
        d = int(rng.integers(2, 16))
        B = rng.integers(-10**4, 10**4, (d, d))
        R = lll(B, 0.99)
        trials += 1
        ok += is_lll_reduced(R, Fraction(99, 100)) and np.array_equal(R, np.array(lll_integer(B, Fraction(99, 100))))
    timing = []
    for d in [5, 10, 15, 20, 30, 40]:
        B = rng.integers(-100, 100, (d, d))
        row = {"d": d}
        if d <= 20:
            _, row["exact"] = timed(lambda: lll_exact(B))
        _, row["integer"] = timed(lambda: lll_integer(B))
        _, row["float"] = timed(lambda: lll(B, 0.75))
        timing.append(row)
        print("  LLL", row)
    hermite = []
    for d in [20, 40, 60, 80]:
        vals = []
        for _ in range(3):
            n = d // 2
            A = rng.integers(0, 257, (d - n, n))
            Bq = np.zeros((d, d), dtype=np.int64)
            Bq[:n, :n] = np.eye(n, dtype=np.int64)
            Bq[:n, n:] = A.T
            Bq[n:, n:] = 257 * np.eye(d - n, dtype=np.int64)
            vals.append(root_hermite_factor(lll(Bq, 0.99)))
        hermite.append({"d": d, "delta0": float(np.mean(vals))})
    return {"random_bases": trials, "certified": int(ok), "timing": timing, "hermite": hermite}


def attack_curve(q=257, sigma=4.0):
    rows = []
    trials = 4 if QUICK else 12
    for n in range(4, 37, 2):
        m = attack.best_m(n, q, sigma, 3 * n)
        wins, secs = 0, []
        for _ in range(trials):
            A, b, s, e = attack.instance(n, m, q, sigma, rng)
            r = attack.recover(A, b, q)
            wins += r["secret"] is not None and np.array_equal(r["secret"], s)
            secs.append(r["seconds"])
        rows.append({"n": n, "m": m, "dimension": m + 1, "success": wins / trials, "trials": trials,
                     "seconds": float(np.mean(secs)), "predicted": attack.predicted_success(n, m, q, sigma)})
        print(f"  n={n:2} m={m:3}: {wins}/{trials}  {np.mean(secs):.2f} s")
    return {"q": q, "sigma": sigma, "rows": rows}


def ntt_speed():
    out = []
    for n, q in [(256, 7681), (512, 12289), (1024, 12289)]:
        T = NTT(n, q)
        a, b = rng.integers(0, q, n), rng.integers(0, q, n)
        _, tn = timed(lambda: T.multiply(a, b), 200)
        _, ts = timed(lambda: schoolbook(a, b, q), 20)
        out.append({"n": n, "q": q, "ntt_ms": tn * 1e3, "schoolbook_ms": ts * 1e3})
    return out


def mlkem():
    rows = []
    for p in kyber.PARAMS.values():
        (ek, dk), tk = timed(lambda: kyber.keygen(p), 20)
        (K, c), te = timed(lambda: kyber.encaps(p, ek), 20)
        _, td = timed(lambda: kyber.decaps(p, dk, c), 20)
        f = failure_probability(p)
        law = coefficient_law(p)
        xs = law.support
        keep = law.p > 1e-300
        rows.append({"set": p.name, "k": p.k, "eta1": p.eta1, "eta2": p.eta2, "du": p.du, "dv": p.dv,
                     "ek": p.ek_bytes, "dk": p.dk_bytes, "ct": p.ct_bytes,
                     "keygen_ms": tk * 1e3, "encaps_ms": te * 1e3, "decaps_ms": td * 1e3,
                     "log2_failure": f["log2"], "std": f["std"],
                     "law": {"x": xs[keep][::4].tolist(), "log10p": np.log10(law.p[keep][::4]).round(3).tolist()}})
        print(f"  {p.name}: failure 2^{f['log2']:.1f}, encaps {te*1e3:.1f} ms")
    return rows


def extrapolate(rows):
    """The same primal attack against real parameters, by the ADPS16 core-SVP criterion (attack.core_svp).

    Kyber's own security analysis uses this criterion, so its published core-SVP numbers are the check:
    ML-KEM-512: β = 406 → 2^118, ML-KEM-768: β = 623 → 2^182, ML-KEM-1024: β = 873 → 2^255 (round-3 spec, Table 4)."""
    published = {"ML-KEM-512": 118, "ML-KEM-768": 182, "ML-KEM-1024": 255}
    out = []
    for p in kyber.PARAMS.values():
        sigma = math.sqrt(p.eta1 / 2)
        r = attack.core_svp(p.k * kyber.N, kyber.Q, sigma, p.k * kyber.N, small_secret=True)
        out.append({"label": p.name, "n": p.k * kyber.N, "q": kyber.Q, "sigma": sigma, **r,
                    "published_log2": published[p.name]})
        print(f"  {p.name}: β {r['beta']}  2^{math.floor(r['log2_cost'])} (published 2^{published[p.name]})")
    # the toy instances attacked above need far less than BKZ-50: LLL alone reaches δ₀ ≈ 1.022
    toy = []
    for r in rows:
        d = r["dimension"]
        need = math.exp((math.log(attack.gap(r["n"], r["m"], 257, 4.0) / 0.4)) / d)
        toy.append({"n": r["n"], "delta0_needed": need})
    return {"kyber": out, "toy": toy}


def plots(M):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    R = ROOT / "results"
    f = M["failure"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    s = [r["sigma"] for r in f["rows"]]
    ax.semilogy(s, [max(r["exact"], 1e-12) for r in f["rows"]], "-", color="#28305e", label="exact (convolution)")
    ax.semilogy(s, [max(r["normal"], 1e-12) for r in f["rows"]], ":", color="#b5413b", label="Gaussian approximation")
    meas = [(r["sigma"], r["measured"], r["stderr"]) for r in f["rows"] if r["measured"] > 0]
    ax.errorbar([a for a, _, _ in meas], [b for _, b, _ in meas], yerr=[2 * c for _, _, c in meas], fmt="o",
                color="#c48a1c", label="measured (±2 s.e.)")
    ax.semilogy(s, [min(r["bound"], 1) for r in f["rows"]], "--", color="#555", label="guaranteed bound (Chernoff)")
    ax.set_ylim(1e-11, 1)
    ax.set_xlabel("error width σ")
    ax.set_ylabel("bit decryption failure rate")
    ax.set_title(f"Regev encryption, n={f['n']}, m={f['m']}, q={f['q']}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(R / "failure_vs_noise.png", dpi=150)
    plt.close(fig)

    a = M["attack"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    n = [r["n"] for r in a["rows"]]
    ax.plot(n, [r["success"] for r in a["rows"]], "o-", color="#28305e", label="secret recovered")
    ax2 = ax.twinx()
    ax2.plot(n, [r["seconds"] for r in a["rows"]], "s--", color="#c48a1c", ms=4, label="seconds per attack")
    ax2.set_ylabel("seconds (LLL, CPython)")
    border = [r["n"] for r in a["rows"] if r["predicted"]]
    if border:
        ax.axvline(max(border) + 1, color="#b5413b", lw=0.8)
        ax.text(max(border) + 1.3, 0.85, "estimate:\nLLL's reach", fontsize=8, color="#b5413b")
    ax.set_xlabel("LWE dimension n")
    ax.set_ylabel("success rate")
    ax.set_title(f"Kannan embedding + LLL, q={a['q']}, σ={a['sigma']}")
    fig.tight_layout()
    fig.savefig(R / "attack_success.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for r, c in zip(M["mlkem"], ["#28305e", "#b5413b", "#c48a1c"]):
        ax.plot(r["law"]["x"], r["law"]["log10p"], color=c, label=f"{r['set']}: 2^{r['log2_failure']:.1f}")
    ax.axvline(kyber.Q / 4, color="#555", lw=0.8)
    ax.axvline(-kyber.Q / 4, color="#555", lw=0.8)
    ax.set_ylim(-60, 0)
    ax.set_xlabel("error in one coefficient of w − m·⌈q/2⌋")
    ax.set_ylabel("log₁₀ probability")
    ax.set_title("ML-KEM decryption noise against the ±q/4 window")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(R / "mlkem_noise.png", dpi=150)
    plt.close(fig)


def main():
    M = {}
    print("Regev failure rate vs noise")
    M["failure"] = failure_curve()
    print("LLL")
    M["lll"] = lll_checks()
    print("Attack")
    M["attack"] = attack_curve()
    print("NTT")
    M["ntt"] = ntt_speed()
    print("ML-KEM")
    M["mlkem"] = mlkem()
    print("Extrapolation")
    M["extrapolation"] = extrapolate(M["attack"]["rows"])
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "data" / "web").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(M, indent=1))
    (ROOT / "data" / "web" / "metrics.json").write_text(json.dumps(M))
    plots(M)
    print("wrote results/ and data/web/metrics.json")


if __name__ == "__main__":
    main()
