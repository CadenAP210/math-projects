"""Every number in the README and on the page comes from this script.

    python3 scripts/analyze.py            # full run (a few minutes)
    python3 scripts/analyze.py --quick    # small grids, for checking the script itself

Writes results/metrics.json, data/web/metrics.json and the plots in results/. PyWavelets is not installed here;
the reference values it would give are checked in the tests against closed forms instead.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sparsity import compress, cs, dwt, experiments, filters  # noqa: E402

QUICK = "--quick" in sys.argv
RESULTS = ROOT / "results"
WEB = ROOT / "data" / "web"
IMAGES = {k: v.astype(float) for k, v in np.load(ROOT / "data" / "images.npz").items()}
PHOTOS = ("pagoda", "dahlia", "shapes")
SMALL = ("pagoda64", "dahlia64", "shapes64", "digit64")
TITLES = {"pagoda": "Pagoda", "dahlia": "Dahlia", "shapes": "Shapes", "digit": "Digit"}
INK = "#2a2723"
COLORS = {"haar": "#b5462f", "d4": "#2f6f8f", "d6": "#7a8b3a", "d8": "#8a5a9e"}
KIND_COLORS = {"multilevel": "#b5462f", "random": "#2f6f8f", "gaussian": "#7a8b3a", "lowpass": "#6b6560"}


def timed(f, *a, **k):
    t = time.perf_counter()
    out = f(*a, **k)
    return out, time.perf_counter() - t


def r(v, d=2):
    return None if v is None or not np.isfinite(v) else round(float(v), d)


# ------------------------------------------------------------------------------------------------ wavelets


def wavelet_metrics():
    out = {"filters": {}, "transform": {}, "sparsity": {}, "compression": {}}
    for name, h in filters.WAVELETS.items():
        W = dwt.matrix(64, h)
        out["filters"][name] = {
            "taps": [float(v) for v in h],
            "orthogonality_error": float(np.abs(W @ W.T - np.eye(64)).max()),
        }
    for name, h in filters.WAVELETS.items():
        img = IMAGES["pagoda256"]
        c, t = timed(dwt.wavedec2, img, h)
        back = dwt.waverec2(c, h)
        out["transform"][name] = {
            "levels": dwt.max_levels(256, h),
            "reconstruction_error": float(np.abs(back - img).max()),
            "energy_error": float(abs((c**2).sum() - (img**2).sum()) / (img**2).sum()),
            "ms_256": r(1000 * t, 1),
        }
    for p in PHOTOS:
        img = IMAGES[f"{p}256"]
        c = dwt.wavedec2(img, filters.get("d4"))
        detail = c[~dwt.coarse_mask(img.shape, dwt.max_levels(256, filters.get("d4")))]
        out["sparsity"][p] = {
            "energy_top5_wavelet": r(compress.energy_in_largest(c, 0.05), 4),
            "energy_top5_pixels": r(compress.energy_in_largest(img, 0.05), 4),
            "energy_top5_pixels_centered": r(compress.energy_in_largest(img - img.mean(), 0.05), 4),
            "detail_below_1pct": r(float(np.mean(np.abs(detail) < 0.01 * np.abs(c).max())), 4),
            "haar_nonzero_fraction": r(float(np.mean(np.abs(dwt.wavedec2(img, filters.haar())) > 1e-6)), 4),
        }
    fractions = [0.01, 0.02, 0.05, 0.1, 0.2]
    for p in PHOTOS:
        out["compression"][p] = {
            w: {str(f): r(v) for f, v in zip(fractions, compress.psnr_curve(IMAGES[f"{p}256"], w, np.array(fractions)))}
            for w in filters.WAVELETS
        }
    return out


def plot_sparsity():
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    h = filters.get("d4")
    for j, p in enumerate(PHOTOS):
        img = IMAGES[f"{p}256"]
        c = dwt.wavedec2(img, h)
        detail = c[~dwt.coarse_mask(img.shape, dwt.max_levels(256, h))]
        ax = axes[0, j]
        bins = np.linspace(-1, 1, 161)
        ax.hist(img.ravel(), bins=bins, color="#6b6560", alpha=0.75, label="pixels")
        ax.hist(detail.ravel() / np.abs(detail).max(), bins=bins, color=COLORS["d4"], alpha=0.75, label="wavelet details")
        ax.set_yscale("log")
        ax.set_title(TITLES[p], fontsize=11, color=INK)
        ax.set_xlabel("value (details scaled to the largest)")
        if j == 0:
            ax.set_ylabel("count")
            ax.legend(frameon=False, fontsize=9)
        ax = axes[1, j]
        k = np.arange(1, img.size + 1) / img.size
        ax.loglog(k, compress.magnitude_decay(img - img.mean()), color="#6b6560", label="pixels (mean removed)")
        ax.loglog(k, compress.magnitude_decay(c), color=COLORS["d4"], label="D4 coefficients")
        ax.set_ylim(1e-6, 1.5)
        ax.set_xlabel("fraction of entries, largest first")
        if j == 0:
            ax.set_ylabel("magnitude / largest")
            ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "sparsity.png", dpi=150)
    plt.close(fig)


def plot_psnr():
    fractions = np.geomspace(0.003, 0.5, 40)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=False)
    for ax, p in zip(axes, PHOTOS):
        for w, h in filters.WAVELETS.items():
            curve = compress.psnr_curve(IMAGES[f"{p}256"], w, fractions)
            ax.semilogx(fractions * 100, np.minimum(curve, 80), color=COLORS[w], label=filters.NAMES[w])
        ax.set_title(TITLES[p], fontsize=11, color=INK)
        ax.set_xlabel("coefficients kept (%)")
        ax.set_ylim(15, 80)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("PSNR (dB, capped at 80)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "psnr.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ sensing


def solver_metrics():
    rng = np.random.default_rng(4)
    n, m, k = 400, 160, 30
    A = cs.gaussian(m, n, rng)
    x = np.zeros(n)
    x[rng.choice(n, k, replace=False)] = rng.normal(size=k)
    y = A @ x
    op = cs.Dense(A)
    lam = 0.02 * cs.lam_max(op, y)
    ref = cs.ista(op, y, lam, 50000, fast=True, tol=1e-15)
    F_star = cs.objective(op, y, ref.x, lam)
    iters = 1000 if not QUICK else 200
    slow = np.array(cs.ista(op, y, lam, iters, record=True).objective) - F_star
    fast = np.array(cs.ista(op, y, lam, iters, fast=True, record=True).objective) - F_star
    L = op.norm_squared()
    R2 = float(ref.x @ ref.x)
    kk = np.arange(1, iters + 1)

    def first_below(v, eps):
        hits = np.flatnonzero(v < eps)
        return int(hits[0] + 1) if hits.size else None

    out = {
        "n": n, "m": m, "k": k, "lam_ratio": 0.02,
        "ista_iters_to_1e-6": first_below(slow, 1e-6 * F_star),
        "fista_iters_to_1e-6": first_below(fast, 1e-6 * F_star),
        "ista_gap_100": float(slow[99] / F_star), "fista_gap_100": float(fast[99] / F_star),
        "ista_bound_holds": bool(np.all(slow <= L * R2 / (2 * kk) + 1e-12)),
        "fista_bound_holds": bool(np.all(fast <= 2 * L * R2 / (kk + 1) ** 2 + 1e-12)),
    }
    fig, ax = plt.subplots(figsize=(6.2, 4))
    ax.loglog(kk, slow / F_star, color=COLORS["d4"], label="ISTA")
    ax.loglog(kk, fast / F_star, color=COLORS["haar"], label="FISTA")
    ax.loglog(kk, L * R2 / (2 * kk) / F_star, color=COLORS["d4"], ls=":", label="ISTA bound  L‖x*‖²/2k")
    ax.loglog(kk, 2 * L * R2 / (kk + 1) ** 2 / F_star, color=COLORS["haar"], ls=":", label="FISTA bound  2L‖x*‖²/(k+1)²")
    ax.set_ylim(1e-14, 1e3)
    ax.set_xlabel("iteration k")
    ax.set_ylabel("(F(x_k) − F*) / F*")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS / "ista_fista.png", dpi=150)
    plt.close(fig)

    # L1 against least squares, and against the LP from project 15, on one problem.
    rng = np.random.default_rng(5)
    A = cs.gaussian(100, 250, rng)
    x = np.zeros(250)
    x[rng.choice(250, 20, replace=False)] = rng.normal(size=20)
    y = A @ x
    xb, cert = cs.basis_pursuit_lp(A, y)
    rel = lambda v: float(np.linalg.norm(v - x) / np.linalg.norm(x))
    out["vector"] = {
        "n": 250, "m": 100, "k": 20,
        "l1_error": rel(cs.recover(A, y)),
        "lp_error": rel(xb), "lp_certificate": bool(cert.valid),
        "least_squares_error": rel(cs.min_norm(A, y)),
    }
    return out


def rip_metrics():
    m, n = 200, 400
    rows = []
    for k in (5, 10, 20, 40, 80):
        s = experiments.rip_spread(m, n, k, draws=200 if not QUICK else 30, seed=k)
        rows.append({"k": k, "min": float(s[:, 0].min()), "max": float(s[:, 1].max()),
                     "delta": float(max(1 - s[:, 0].min(), s[:, 1].max() - 1))})
    return {"m": m, "n": n, "rows": rows}


def phase_metrics():
    n = 200 if not QUICK else 60
    deltas = np.round(np.linspace(0.05, 0.95, 19 if not QUICK else 5), 4)
    rhos = np.round(np.linspace(0.025, 0.975, 20 if not QUICK else 5), 4)
    trials = 30 if not QUICK else 4
    t = time.perf_counter()
    rate = experiments.phase_transition(n, deltas, rhos, trials, seed=11,
                                        progress=lambda j, J: print(f"  phase transition column {j}/{J}", flush=True))
    secs = time.perf_counter() - t
    fine = np.linspace(0.01, 0.99, 99)
    theory = cs.transition_curve(fine)
    # Empirical 50% boundary per column, by linear interpolation in ρ.
    boundary = []
    for j in range(len(deltas)):
        col = rate[:, j]
        cross = np.flatnonzero((col[:-1] >= 0.5) & (col[1:] < 0.5))
        if cross.size:
            i = cross[0]
            boundary.append(float(rhos[i] + (col[i] - 0.5) / (col[i] - col[i + 1]) * (rhos[i + 1] - rhos[i])))
        else:
            boundary.append(None)
    th = cs.transition_curve(deltas)
    gaps = [abs(b - t_) for b, t_ in zip(boundary, th) if b is not None]

    fig, ax = plt.subplots(figsize=(6.4, 5))
    im = ax.imshow(rate, origin="lower", aspect="auto", cmap="gray",
                   extent=[deltas[0] - 0.025, deltas[-1] + 0.025, rhos[0] - 0.025, rhos[-1] + 0.025])
    ax.plot(fine, theory, color=COLORS["haar"], lw=2, label="theory (Donoho–Tanner)")
    ax.set_xlabel("δ = m / n   (measurements per unknown)")
    ax.set_ylabel("ρ = k / m   (nonzeros per measurement)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="upper left", labelcolor="white")
    fig.colorbar(im, ax=ax, label="fraction of trials recovered")
    fig.tight_layout()
    fig.savefig(RESULTS / "phase_transition.png", dpi=150)
    plt.close(fig)
    return {
        "n": n, "trials": trials, "deltas": deltas.tolist(), "rhos": rhos.tolist(), "rate": rate.round(4).tolist(),
        "theory_fine": {"delta": fine.round(3).tolist(), "rho": theory.round(4).tolist()},
        "boundary": boundary, "theory": th.round(4).tolist(),
        "mean_gap": float(np.mean(gaps)) if gaps else None, "max_gap": float(np.max(gaps)) if gaps else None,
        "seconds": round(secs, 1),
    }


def image_metrics():
    fractions = [0.1, 0.25, 0.5] if not QUICK else [0.25]
    out = {"table": {}, "timing": {}}
    for name in SMALL:
        img = IMAGES[name]
        row = {}
        for f in fractions:
            cell = {}
            for kind in experiments.KINDS:
                res, t = timed(experiments.recover_image, img, f, "d4", kind)
                cell[kind] = r(compress.psnr(img, res["image"]))
                if kind == "multilevel":
                    cell["multilevel_linear"] = r(compress.psnr(img, res["linear"]))
                if kind == "gaussian":
                    cell["least_squares"] = r(compress.psnr(img, res["linear"]))
                out["timing"].setdefault(kind, []).append(t)
            cell["best_k_third"] = r(compress.psnr_curve(img, "d4", np.array([f / 3]))[0])
            row[str(f)] = cell
        out["table"][name[:-2]] = row
    out["timing"] = {k: r(1000 * float(np.median(v)), 0) for k, v in out["timing"].items()}

    # Noise: PSNR against measurement noise, multilevel at 25%, with λ scaled to the noise.
    img = IMAGES["dahlia64"]
    noise_rows = []
    for noise in (0.0, 0.01, 0.03, 0.1):
        best = None
        for lr in (1e-3, 3e-3, 1e-2, 3e-2):
            res = experiments.recover_image(img, 0.25, "d4", "multilevel", noise=noise, lam_ratio=lr)
            p = compress.psnr(img, res["image"])
            if best is None or p > best[1]:
                best = (lr, p, compress.psnr(img, res["linear"]))
        noise_rows.append({"noise": noise, "lam_ratio": best[0], "l1": r(best[1]), "linear": r(best[2])})
    out["noise"] = noise_rows

    # Larger images: what the page's hero does, timed in CPython.
    big = {}
    d128 = IMAGES["dahlia256"].reshape(128, 2, 128, 2).mean(axis=(1, 3))
    for f in (0.1, 0.25):
        res, t = timed(experiments.recover_image, d128, f)
        big[str(f)] = {"psnr": r(compress.psnr(d128, res["image"])), "linear": r(compress.psnr(d128, res["linear"])),
                       "ms": r(1000 * t, 0)}
    out["dahlia128"] = big

    # Sweep of measurement fraction for the curves figure.
    sweep_f = np.round(np.geomspace(0.04, 0.6, 9 if not QUICK else 3), 3)
    sweep = {}
    for name in ("dahlia64", "digit64"):
        img = IMAGES[name]
        sweep[name[:-2]] = {kind: [r(compress.psnr(img, experiments.recover_image(img, f, "d4", kind)["image"])) for f in sweep_f]
                            for kind in experiments.KINDS}
    out["sweep"] = {"fractions": sweep_f.tolist(), "psnr": sweep}

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    labels = {"multilevel": "multilevel Hadamard + L1", "random": "scrambled Hadamard + L1",
              "gaussian": "Gaussian + L1", "lowpass": "lowest Hadamard, linear"}
    for ax, name in zip(axes, ("dahlia", "digit")):
        for kind in experiments.KINDS:
            ax.semilogx(sweep_f * 100, sweep[name][kind], marker="o", ms=3.5, color=KIND_COLORS[kind], label=labels[kind])
        ax.set_title(TITLES[name] + " (64 × 64)", fontsize=11, color=INK)
        ax.set_xlabel("measurements (% of pixels)")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("PSNR (dB)")
    axes[1].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(RESULTS / "recovery_curves.png", dpi=150)
    plt.close(fig)

    # A picture grid: one row per image, columns: original, multilevel L1, its linear answer, Gaussian L1,
    # Gaussian least squares.
    cols = [("original", None), ("multilevel + L1", "multilevel"), ("same patterns, linear", "multilevel_linear"),
            ("Gaussian + L1", "gaussian"), ("Gaussian, least squares", "gaussian_ls")]
    fig, axes = plt.subplots(len(SMALL), len(cols), figsize=(10, 8.4))
    for i, name in enumerate(SMALL):
        img = IMAGES[name]
        ml = experiments.recover_image(img, 0.25, "d4", "multilevel")
        ga = experiments.recover_image(img, 0.25, "d4", "gaussian")
        pics = {"multilevel": ml["image"], "multilevel_linear": ml["linear"], "gaussian": ga["image"], "gaussian_ls": ga["linear"]}
        for j, (title, key) in enumerate(cols):
            ax = axes[i, j]
            pic = img if key is None else pics[key]
            ax.imshow(np.clip(pic, 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(title, fontsize=9.5, color=INK)
            if key is not None:
                ax.set_xlabel(f"{compress.psnr(img, pic):.1f} dB", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "recovery.png", dpi=150)
    plt.close(fig)
    return out


# ------------------------------------------------------------------------------------------------ main


def main():
    RESULTS.mkdir(exist_ok=True)
    WEB.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    metrics = {}
    for key, fn in [("wavelets", wavelet_metrics), ("solver", solver_metrics), ("rip", rip_metrics),
                    ("phase", phase_metrics), ("images", image_metrics)]:
        print(key, flush=True)
        metrics[key] = fn()
    plot_sparsity()
    plot_psnr()
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=1))
    web = {"phase": metrics["phase"], "images": {k: metrics["images"][k] for k in ("table", "sweep", "noise")},
           "sparsity": metrics["wavelets"]["sparsity"], "compression": metrics["wavelets"]["compression"],
           "solver": metrics["solver"], "rip": metrics["rip"]}
    (WEB / "metrics.json").write_text(json.dumps(web, separators=(",", ":")))
    print(json.dumps({k: v for k, v in metrics.items() if k != "phase"}, indent=1)[:6000])
    print("phase gaps", metrics["phase"]["mean_gap"], metrics["phase"]["max_gap"], metrics["phase"]["seconds"], "s")


if __name__ == "__main__":
    main()
