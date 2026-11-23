"""Every figure and number in the README, and the saved data the web page draws.

    python3 scripts/analyze.py          # about five minutes
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from spectral import diff as D  # noqa: E402
from spectral import fft as F  # noqa: E402
from spectral.ks import KS, lyapunov  # noqa: E402
from spectral.ns import NS2D  # noqa: E402

RESULTS = ROOT / "results"
DATA = ROOT / "data"
RESULTS.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)
INK, BLUE, OCHRE, GREY, RED = "#14233a", "#1f4e8c", "#b7862c", "#8a94a3", "#a8412f"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "savefig.dpi": 160})


def timed(fn, x, budget=0.25):
    """Median of repeated runs, repeating until the budget is spent (at least three runs)."""
    times = []
    t_end = time.perf_counter() + budget
    while len(times) < 3 or time.perf_counter() < t_end:
        t = time.perf_counter()
        fn(x)
        times.append(time.perf_counter() - t)
        if len(times) > 200:
            break
    return float(np.median(times))


def fit(ns, ts):
    return float(np.polyfit(np.log(ns), np.log(ts), 1)[0])


def benchmark():
    rng = np.random.default_rng(0)
    out = {}
    limits = {"naive DFT": 2**12, "recursive": 2**16, "iterative": 2**20, "numpy.fft": 2**20}
    fns = {"naive DFT": F.dft, "recursive": F.fft_recursive, "iterative": F.fft, "numpy.fft": np.fft.fft}
    for name, fn in fns.items():
        rows = []
        n = 8
        while n <= limits[name]:
            x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
            rows.append([n, timed(fn, x)])
            n *= 2
        out[name] = rows
        print(f"  {name:10s} up to N = {rows[-1][0]:>8,}: {rows[-1][1] * 1e3:8.2f} ms")
    slopes = {}
    for name, rows in out.items():
        ns, ts = np.array(rows).T
        big = ns >= 2**9
        slopes[name] = fit(ns[big], ts[big])
    # Against N log N: the slope of log(t / (N log N)) should be near zero.
    ns, ts = np.array(out["iterative"]).T
    big = ns >= 2**10
    slopes["iterative / N log N"] = fit(ns[big], ts[big] / (ns[big] * np.log2(ns[big])))
    print("  slopes:", {k: round(v, 2) for k, v in slopes.items()})
    return out, slopes


def plot_benchmark(bench, slopes):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    colours = {"naive DFT": RED, "recursive": GREY, "iterative": BLUE, "numpy.fft": OCHRE}
    for name, rows in bench.items():
        ns, ts = np.array(rows).T
        ax[0].loglog(ns, ts * 1e3, "o-", ms=3, color=colours[name], label=f"{name} (slope {slopes[name]:.2f})")
    ns = np.geomspace(8, 2**20)
    ref = bench["iterative"][-1]
    ax[0].loglog(ns, ref[1] * 1e3 * ns * np.log2(ns) / (ref[0] * np.log2(ref[0])), ":", color=INK, lw=1,
                 label="N log N")
    ax[0].set_xlabel("N")
    ax[0].set_ylabel("time (ms)")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("Runtime", loc="left")
    for name in ("recursive", "iterative", "numpy.fft"):
        ns, ts = np.array(bench[name]).T
        ax[1].semilogx(ns, ts / (ns * np.log2(ns)) * 1e9, "o-", ms=3, color=colours[name], label=name)
    ax[1].set_xlabel("N")
    ax[1].set_ylabel("time / (N log₂ N)  (ns)")
    ax[1].set_yscale("log")
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].set_title("Divided by N log N: flat means O(N log N)", loc="left")
    fig.tight_layout()
    fig.savefig(RESULTS / "runtime.png")
    plt.close(fig)


def convergence():
    rows = {name: D.convergence(name) for name in D.TEST_FUNCTIONS}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for a, (name, rr) in zip(ax, rows.items()):
        ns = np.array([r["n"] for r in rr])
        a.semilogy(ns, [max(r["spectral"], 1e-17) for r in rr], "o-", color=BLUE, ms=4, lw=2, label="spectral")
        for p, c in zip((2, 4, 6), ("#c9a35a", OCHRE, "#7a5413")):
            a.semilogy(ns, [r[f"fd{p}"] for r in rr], "s--", color=c, ms=3, lw=1, label=f"finite difference, order {p}")
        a.set_title(name, loc="left")
        a.set_xlabel("N (grid points)")
        a.set_ylim(1e-16, 10)
    ax[0].set_ylabel("max error in f′")
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Linear N axis: a straight spectral line is exponential convergence; finite differences bend away",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULTS / "convergence.png")
    plt.close(fig)
    rates = {}
    for name, rr in rows.items():
        ns = np.array([r["n"] for r in rr])
        sp = np.array([r["spectral"] for r in rr])
        pre = (sp > 1e-12) & (ns >= 8)
        if pre.sum() >= 3 and name != "|sin x|³":
            rates[name] = {"spectral_exp_rate": float(np.polyfit(ns[pre], np.log(sp[pre]), 1)[0])}
        else:
            big = ns >= 32
            rates[name] = {"spectral_slope": fit(ns[big], sp[big])}
        big = ns >= 32
        for p in (2, 4, 6):
            rates[name][f"fd{p}_slope"] = fit(ns[big], np.array([r[f"fd{p}"] for r in rr])[big])
    print("  rates:", json.dumps(rates, indent=None))
    return rows, rates


def ks_picture():
    ks = KS(128, 32 * np.pi)
    t0 = time.perf_counter()
    t, U, _ = ks.run(300.0, h=0.25, every=4)
    ms = (time.perf_counter() - t0) * 1000
    fig, ax = plt.subplots(figsize=(6, 7.5))
    ax.imshow(U, aspect="auto", origin="lower", cmap="RdBu_r", extent=[0, ks.length, 0, t[-1]], vmin=-3.2, vmax=3.2,
              interpolation="bilinear")
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_title("Kuramoto–Sivashinsky, L = 32π, N = 128", loc="left")
    fig.tight_layout()
    fig.savefig(RESULTS / "ks.png")
    plt.close(fig)
    print(f"  KS run to t = 300: {ms:.0f} ms")
    lam, tt, logs = lyapunov(KS(64, 22.0), t_end=20000.0)
    print(f"  Lyapunov exponent, L = 22: {lam:.4f}")
    return {"lyapunov_L22": lam, "lyapunov_t": tt[::25].tolist(), "lyapunov_log": logs[::25].tolist(), "run_ms": ms}


def aliasing():
    out = {}
    for de in (True, False):
        s = NS2D(64, nu=0.0, dealias=de)
        w = s.random_field(k_peak=8, seed=3)
        E0, Z0 = s.energy(w), s.enstrophy(w)
        t, hist, spectra = 0.0, [], {}
        for target in np.arange(0.05, 0.501, 0.05):
            while t < target - 1e-12:
                h = min(s.cfl_step(w, 0.4), target - t)
                w = s.step(w, h)
                t += h
            hist.append([round(float(target), 3), s.energy(w) / E0 - 1, s.enstrophy(w) / Z0 - 1])
            if round(target, 2) in (0.25, 0.5):
                spectra[str(round(target, 2))] = s.spectrum(w)[1].tolist()
        k, E = s.spectrum(s.random_field(k_peak=8, seed=3))
        out["dealiased" if de else "aliased"] = {"history": hist, "spectra": spectra}
        out["initial"] = E.tolist()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    k = np.arange(1, 33)
    ax[0].loglog(k, out["initial"], color=GREY, lw=1, label="t = 0")
    ax[0].loglog(k, out["aliased"]["spectra"]["0.5"], color=RED, lw=2, label="aliased, t = 0.5")
    ax[0].loglog(k, out["dealiased"]["spectra"]["0.5"], color=BLUE, lw=2, label="2/3 rule, t = 0.5")
    ax[0].axvline(64 / 3, color=INK, lw=0.6, ls=":")
    ax[0].set_ylim(1e-14, 1)
    ax[0].set_xlabel("k")
    ax[0].set_ylabel("E(k)")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("Energy spectrum, inviscid, N = 64", loc="left")
    for key, c in (("aliased", RED), ("dealiased", BLUE)):
        h = np.array(out[key]["history"])
        ax[1].semilogy(h[:, 0], np.abs(h[:, 1]) + 1e-16, "o-", ms=3, color=c, label=f"{key}: |E/E₀ − 1|")
    ax[1].set_xlabel("t")
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].set_title("Energy should be conserved exactly", loc="left")
    fig.tight_layout()
    fig.savefig(RESULTS / "aliasing.png")
    plt.close(fig)
    print("  aliased energy change at t = 0.5:", f"{out['aliased']['history'][-1][1]:+.2%}",
          " dealiased:", f"{out['dealiased']['history'][-1][1]:+.1e}")
    return out


def turbulence():
    # Taylor–Green check at the resolution used below.
    s = NS2D(64, nu=0.01)
    w0 = s.taylor_green()
    w = s.step(w0, 0.05, 200)
    tg_err = float(np.abs(w - w0 * np.exp(-2 * 0.01 * 10)).max() / np.abs(w0).max())

    s = NS2D(256, nu=1e-4)
    w = s.random_field(k_peak=10, energy=0.5, seed=7)
    t, snaps, t0 = 0.0, {}, time.perf_counter()
    # CFL 1 keeps u k_max h ≈ 2.1, inside RK4's stability limit of about 2.8 on the imaginary axis.
    for target in (0, 2, 5, 10):
        while t < target - 1e-12:
            h = min(s.cfl_step(w, 1.0), target - t)
            w = s.step(w, h)
            t += h
        snaps[target] = w.copy()
    ms = (time.perf_counter() - t0) * 1000
    k, E = s.spectrum(w)
    inertial = (k >= 15) & (k <= 60)
    slopes = {tt: fit(k[inertial], s.spectrum(w_)[1][inertial]) for tt, w_ in snaps.items() if tt > 0}
    slope = slopes[10]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    for a, tt in zip(ax[:2], (2, 10)):
        field = F.ifft2(snaps[tt]).real
        v = np.percentile(np.abs(field), 99.5)
        a.imshow(field, cmap="RdBu_r", vmin=-v, vmax=v, origin="lower", extent=[0, 2 * np.pi] * 2)
        a.set_title(f"vorticity, t = {tt}", loc="left")
        a.set_xticks([])
        a.set_yticks([])
    for tt, c in zip((0, 2, 5, 10), ("#c4ccd8", GREY, "#5b7fb0", BLUE)):
        lab = f"t = {tt}" + (f", slope {slopes[tt]:.2f}" if tt in slopes else "")
        ax[2].loglog(*s.spectrum(snaps[tt]), color=c, lw=1.6, label=lab)
    kk = k[inertial]
    E2 = s.spectrum(snaps[2])[1][inertial]
    ax[2].loglog(kk, 2 * E2[0] * (kk / kk[0]) ** -3, ":", color=INK, lw=1.2, label="k⁻³ (Kraichnan)")
    ax[2].set_ylim(1e-12, 1)
    ax[2].set_xlabel("k")
    ax[2].set_ylabel("E(k)")
    ax[2].legend(frameon=False, fontsize=8)
    ax[2].set_title("energy spectrum, fitted over 15 ≤ k ≤ 60", loc="left")
    fig.tight_layout()
    fig.savefig(RESULTS / "turbulence.png")
    plt.close(fig)
    print(f"  Taylor–Green relative error at t = 10: {tg_err:.1e}; 256² run {ms / 1000:.0f} s; slopes {slopes}")
    return {"taylor_green_error": tg_err, "spectrum_slope": slope, "slopes": {str(t): v for t, v in slopes.items()}, "k": k.tolist(),
            "spectra": {str(tt): s.spectrum(w_)[1].tolist() for tt, w_ in snaps.items()}, "run_s": ms / 1000}


def main():
    print("benchmark")
    bench, slopes = benchmark()
    plot_benchmark(bench, slopes)
    print("convergence")
    conv, rates = convergence()
    print("Kuramoto–Sivashinsky")
    ks = ks_picture()
    print("aliasing")
    alias = aliasing()
    print("2-D turbulence")
    turb = turbulence()
    metrics = {"slopes": slopes, "rates": rates, "ks": {k: v for k, v in ks.items() if not isinstance(v, list)},
               "aliasing": {k: alias[k]["history"][-1] for k in ("aliased", "dealiased")},
               "turbulence": {k: turb[k] for k in ("taylor_green_error", "slopes", "run_s")}}
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (DATA / "results.json").write_text(json.dumps({"benchmark": bench, "slopes": slopes, "convergence": conv,
                                                   "rates": rates, "ks": ks, "aliasing": alias,
                                                   "turbulence": turb}))
    print("wrote results/ and data/results.json")


if __name__ == "__main__":
    main()
