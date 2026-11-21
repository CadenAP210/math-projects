"""Measure everything the README reports, and write results/ and the web page's data/.

1. Leapfrog: energy error against step size, reversibility, and the volume of a blob of phase space,
   against Euler.
2. Random-walk Metropolis, HMC and NUTS on four targets (correlated 2-D Gaussian, banana, 100-dimensional
   Gaussian, German credit posterior): effective samples per second and per gradient, four chains each.
3. Neal's funnel, centred and non-centred: divergences, how far down the neck the chains get, R̂.
4. The German credit posterior from four NUTS chains with autodiff gradients: the coefficient table.

About four minutes on a laptop. Needs numpy and matplotlib.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "01-autodiff-engine"))

from hmc import credit, diagnostics as D, samplers as S, targets as T  # noqa: E402
from hmc.integrators import euler, jacobian_determinant, kinetic, leapfrog  # noqa: E402

RESULTS = ROOT / "results"
DATA = ROOT / "data"
CHAINS = 4


def leapfrog_checks() -> dict:
    t = T.correlated_2d(0.9)
    q0, p0 = np.array([1.0, -0.5]), np.array([0.3, 0.8])
    one = np.ones(2)
    H0 = t.potential(q0) + kinetic(p0, one)
    rows = []
    for eps in (0.4, 0.2, 0.1, 0.05, 0.025):
        n = int(round(4.0 / eps))
        q, p, g, worst = q0, p0, t.potential_and_grad(q0)[1], 0.0
        qe, pe, ge, worst_e = q0, p0, g, 0.0
        for _ in range(n):
            q, p, U, g = leapfrog(q, p, g, eps, 1, t.potential_and_grad, one)
            worst = max(worst, abs(U + kinetic(p, one) - H0))
            qe, pe, Ue, ge = euler(qe, pe, ge, eps, 1, t.potential_and_grad, one)
            worst_e = max(worst_e, abs(Ue + kinetic(pe, one) - H0))
        rows.append({"eps": eps, "leapfrog": worst, "euler": worst_e})

    b = T.banana()
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(200):
        q, p = b.exact(1, rng)[0], rng.standard_normal(2)
        g = b.potential_and_grad(q)[1]
        q1, p1, _, g1 = leapfrog(q, p, g, 0.05, 100, b.potential_and_grad, one)
        q2, p2, _, _ = leapfrog(q1, -p1, g1, 0.05, 100, b.potential_and_grad, one)
        errs.append(max(np.abs(q2 - q).max(), np.abs(p2 + p).max()))

    def det(fn):
        def f(z):
            q1, p1, _, _ = fn(z[:2], z[2:], b.potential_and_grad(z[:2])[1], 0.1, 20, b.potential_and_grad, one)
            return np.concatenate([q1, p1])
        return jacobian_determinant(f, np.array([0.5, -0.3, 0.4, 0.9]))

    return {"energy": rows, "reversibility_max": float(max(errs)), "det_leapfrog": det(leapfrog),
            "det_euler": det(euler)}


def compare(rng_seed: int = 1) -> dict:
    cases = [
        ("Gaussian, ρ = 0.95", T.correlated_2d(0.95), 1000, 10_000),
        ("Banana", T.banana(), 1000, 10_000),
        ("100-D Gaussian", T.scaled_gaussian(100), 1000, 40_000),
        ("German credit, 49-D", credit.target("autodiff"), 1000, 40_000),
    ]
    out = []
    for name, target, n, n_rw in cases:
        for method in ("rwm", "hmc", "nuts"):
            draws = n_rw if method == "rwm" else n
            chains = [S.sample(target, method, n_draws=draws, n_warmup=draws if method == "rwm" else 1000,
                               rng=np.random.default_rng(rng_seed + 100 * k)) for k in range(CHAINS)]
            x = np.stack([c.draws for c in chains])
            ess = np.array([D.ess(x[:, :, j]) for j in range(target.dim)])
            rh = max(D.rhat(x[:, :, j]) for j in range(target.dim))
            secs = sum(c.seconds for c in chains)
            grads = sum(int(c.n_grad.sum()) for c in chains)
            out.append({"target": name, "method": chains[0].method, "key": method, "draws": int(x.shape[0] * x.shape[1]),
                        "min_ess": float(ess.min()), "median_ess": float(np.median(ess)), "rhat_max": float(rh),
                        "seconds": secs, "grads": grads, "ess_per_s": float(ess.min() / secs),
                        "ess_per_1000_grads": float(1000 * ess.min() / grads),
                        "step_size": float(np.mean([c.step_size for c in chains])),
                        "accept": float(np.mean([c.accept.mean() for c in chains])),
                        "divergences": int(sum(c.divergences for c in chains)),
                        "acf": D.autocorrelation(x[0, :, int(np.argmin(ess))], 60).tolist()})
            print(f"  {name:22} {method:4} min ESS {ess.min():8.0f}  {ess.min() / secs:9.0f}/s  R̂ {rh:.3f}", flush=True)
    return {"rows": out}


def funnel_study() -> dict:
    t = T.funnel()
    out = {}
    for key, target in (("centred", t), ("noncentred", T.funnel_noncentered())):
        chains = [S.nuts(target, n_draws=2000, n_warmup=1000, rng=np.random.default_rng(10 + k)) for k in range(CHAINS)]
        draws = np.stack([c.draws for c in chains])
        if key == "noncentred":
            draws = T.funnel_from_noncentered(draws)
        v = draws[:, :, 0]
        out[key] = {"divergences": int(sum(c.divergences for c in chains)),
                    "per_chain_divergences": [c.divergences for c in chains],
                    "v_q01": float(np.quantile(v, 0.01)), "v_sd": float(v.std()), "rhat_v": D.rhat(v),
                    "ess_v": D.ess(v), "step_size": [c.step_size for c in chains],
                    "points": [[round(float(a), 3), round(float(b), 3), int(d)] for c, dr in zip(chains, draws)
                               for a, b, d in zip(dr[::4, 0], dr[::4, 1], c.divergent[::4])]}
        print(f"  funnel {key}: divergences {out[key]['divergences']}, v 1% quantile {out[key]['v_q01']:.2f}, "
              f"sd {out[key]['v_sd']:.2f}, R̂ {out[key]['rhat_v']:.3f}", flush=True)
    exact = t.exact(400_000, np.random.default_rng(0))
    out["exact"] = {"v_q01": float(np.quantile(exact[:, 0], 0.01)), "v_sd": float(exact[:, 0].std())}
    return out


def credit_posterior() -> dict:
    target = credit.target("autodiff")
    t0 = time.perf_counter()
    chains = [S.nuts(target, n_draws=1000, n_warmup=1000, rng=np.random.default_rng(20 + k)) for k in range(CHAINS)]
    x = np.stack([c.draws for c in chains])
    rows = D.summary(x, target.labels)
    return {"rows": rows, "seconds": time.perf_counter() - t0, "divergences": sum(c.divergences for c in chains),
            "grads_per_draw": float(np.mean([c.n_grad.mean() for c in chains])),
            "trace": {target.labels[j]: x[:, ::2, j].round(4).tolist() for j in (0, 1, 10)}}


def plot(lf, comp, fun, post) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paper, ink, grid = "#eef2e4", "#2f3436", "#c9d6b8"
    colours = {"rwm": "#8a8f84", "hmc": "#c8372d", "nuts": "#2a5aa8"}

    def style(ax):
        ax.set_facecolor(paper)
        ax.grid(True, color=grid, lw=0.6)
        for s in ax.spines.values():
            s.set_color("#a8b59a")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), facecolor=paper)
    for ax, name in zip(axes, ("Gaussian, ρ = 0.95", "100-D Gaussian")):
        style(ax)
        for r in comp["rows"]:
            if r["target"] == name:
                ax.plot(r["acf"], color=colours[r["key"]], lw=2, label=r["method"])
        ax.axhline(0, color=ink, lw=0.8)
        ax.set_title(f"{name}: slowest coordinate", fontsize=10, color=ink)
        ax.set_xlabel("lag")
    axes[0].set_ylabel("autocorrelation")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "autocorrelation.png", dpi=160, facecolor=paper)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4), facecolor=paper)
    style(ax)
    e = [r["eps"] for r in lf["energy"]]
    ax.loglog(e, [r["leapfrog"] for r in lf["energy"]], "o-", color=colours["nuts"], lw=2, label="leapfrog")
    ax.loglog(e, [r["euler"] for r in lf["energy"]], "o-", color=colours["hmc"], lw=2, label="Euler")
    ax.loglog(e, [0.5 * x * x for x in e], ":", color=ink, lw=1, label="slope 2")
    ax.set_xlabel("step size ε")
    ax.set_ylabel("worst |H − H₀| over t ∈ [0, 4]")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "energy_error.png", dpi=160, facecolor=paper)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=paper, sharey=True)
    for ax, key, title in zip(axes, ("centred", "noncentred"), ("Centred: v and x sampled directly",
                                                                 "Non-centred: sample ṽ, z; set v = 3ṽ, x = e^{v/2} z")):
        style(ax)
        pts = np.array(fun[key]["points"])
        ok = pts[:, 2] == 0
        ax.scatter(pts[ok, 1], pts[ok, 0], s=3, color=colours["nuts"], alpha=0.35, lw=0)
        ax.scatter(pts[~ok, 1], pts[~ok, 0], s=14, color=colours["hmc"], lw=0, label="divergent")
        ax.set_xlim(-20, 20)
        ax.set_ylim(-10, 10)
        ax.set_title(f"{title}\n{fun[key]['divergences']} divergences", fontsize=9.5, color=ink)
        ax.set_xlabel("x₁")
    axes[0].set_ylabel("v")
    fig.tight_layout()
    fig.savefig(RESULTS / "funnel.png", dpi=160, facecolor=paper)
    plt.close(fig)

    rows = sorted(post["rows"][1:], key=lambda r: r["median"])
    fig, ax = plt.subplots(figsize=(7, 11), facecolor=paper)
    style(ax)
    for i, r in enumerate(rows):
        ax.plot([r["q05"], r["q95"]], [i, i], color=colours["nuts"], lw=2)
        ax.plot(r["median"], i, "o", color=ink, ms=3.5)
    ax.axvline(0, color=ink, lw=0.8)
    ax.set_yticks(range(len(rows)), [r["label"] for r in rows], fontsize=7)
    ax.set_xlabel("coefficient on the log odds of bad credit (90% interval)")
    fig.tight_layout()
    fig.savefig(RESULTS / "credit_coefficients.png", dpi=160, facecolor=paper)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    t0 = time.time()
    lf = leapfrog_checks()
    print(f"leapfrog checks in {time.time() - t0:.0f} s", flush=True)
    t0 = time.time()
    comp = compare()
    print(f"sampler comparison in {time.time() - t0:.0f} s", flush=True)
    t0 = time.time()
    fun = funnel_study()
    print(f"funnel in {time.time() - t0:.0f} s", flush=True)
    t0 = time.time()
    post = credit_posterior()
    print(f"credit posterior in {time.time() - t0:.0f} s", flush=True)
    plot(lf, comp, fun, post)
    metrics = {"leapfrog": lf,
               "comparison": [{k: v for k, v in r.items() if k != "acf"} for r in comp["rows"]],
               "funnel": {k: {a: b for a, b in v.items() if a != "points"} for k, v in fun.items()},
               "credit": {"seconds": post["seconds"], "divergences": post["divergences"],
                          "grads_per_draw": post["grads_per_draw"],
                          "rhat_max": max(r["rhat"] for r in post["rows"]),
                          "ess_bulk_min": min(r["ess_bulk"] for r in post["rows"])}}
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (DATA / "results.json").write_text(json.dumps({"comparison": comp["rows"], "funnel": fun, "credit": post,
                                                   "leapfrog": lf}))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
