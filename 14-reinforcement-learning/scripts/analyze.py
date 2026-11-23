"""Every number and figure in the README, plus data/results.json for the web page.

    python3 -u scripts/analyze.py          (about two minutes on a laptop)
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib                                                    # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402

from rl.dp import contraction_ratios, optimal_values, policy_iteration, value_iteration   # noqa: E402
from rl.mdp import cliff_walking, gridworld                         # noqa: E402
from rl.offpolicy import baird, refresh_map, spectral_radius, w_2w  # noqa: E402
from rl.pg import curve, evaluate, gradient_samples, ppo, reinforce  # noqa: E402
from rl.td import band, run                                         # noqa: E402

RESULTS, DATA = ROOT / "results", ROOT / "data"
SEEDS = 20
STEPS = 200_000
GRID = np.linspace(4000, STEPS, 50)

# The hero environment: a small estate with two exits worth different amounts and a field of pits.
HERO = [
    "S....#......",
    ".##..#..XX..",
    ".#...#......",
    ".#.###.##.#.",
    ".#.....#..#G",
    ".####.##..##",
    "......#.....",
    ".X.#....#..g",
]
HERO_REWARDS = {"G": 1.0, "g": 0.5, "X": -1.0}

INK, PINK, BLUE, GREY = "#1d2b3a", "#c2410c", "#2563a8", "#9aa3ad"


def style(ax, title=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
    if title:
        ax.set_title(title, loc="left", fontsize=11)


def rl_job(args):
    name, seed = args
    if name == "reinforce":
        out = reinforce(seed=seed, total_steps=STEPS)
    else:
        out = ppo(seed=seed, total_steps=STEPS, forget_termination=name == "ppo-bug")
    weights = out["agent"].policy.get()
    return name, seed, curve(out["episodes"], GRID).tolist(), float(evaluate(out["agent"]).mean()), weights


def main():
    RESULTS.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    data, metrics = {}, {}
    t0 = time.time()

    # 1. Value iteration and the contraction ------------------------------------------------------
    print("value iteration")
    vi = {}
    for gamma in (0.5, 0.8, 0.9, 0.95, 0.99):
        for episodic in (False, True):
            g = gridworld(HERO, gamma=gamma, slip=0.2, rewards=HERO_REWARDS, episodic=episodic)
            Vs = optimal_values(g)
            _, sweeps, hist = value_iteration(g, keep=True, tol=1e-13)
            err = [float(np.abs(h - Vs).max()) for h in hist]
            err = [e for e in err if e > 1e-12]
            vi[f"{gamma}-{'episodic' if episodic else 'continuing'}"] = err
            if not episodic:
                metrics.setdefault("vi_rate", {})[str(gamma)] = err[-1] / err[-2]
            else:
                metrics.setdefault("vi_rate_episodic", {})[str(gamma)] = float(
                    np.exp(np.polyfit(np.arange(len(err))[-20:], np.log(err[-20:]), 1)[0]))
    g = gridworld(HERO, gamma=0.9, slip=0.2, rewards=HERO_REWARDS)
    ratios = contraction_ratios(g, n=20000, rng=np.random.default_rng(0))
    metrics["contraction"] = {"gamma": 0.9, "max_ratio": float(ratios.max()), "pairs": len(ratios),
                              "violations": int((ratios > 0.9 + 1e-12).sum())}
    _, _, pi_iters, _ = policy_iteration(g)
    _, vi_sweeps, _ = value_iteration(g, tol=1e-10)
    metrics["pi_vs_vi"] = {"policy_iteration": pi_iters, "value_iteration_sweeps_to_1e-10": vi_sweeps}
    rng = np.random.default_rng(1)
    pick = rng.choice(len(ratios), 600, replace=False)
    data["vi"] = vi
    data["ratios"] = np.round(ratios[pick], 6).tolist()
    data["hero"] = {"layout": HERO, "rewards": HERO_REWARDS}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    colors = plt.cm.viridis(np.linspace(0.1, 0.85, 5))
    for c, gamma in zip(colors, (0.5, 0.8, 0.9, 0.95, 0.99)):
        e = np.array(vi[f"{gamma}-continuing"])
        a1.semilogy(e, color=c, lw=1.8, label=f"γ = {gamma}")
        a1.semilogy(e[0] * gamma ** np.arange(len(e)), color=c, lw=0.8, ls="--")
    a1.set_xlim(0, 400)
    a1.set_ylim(1e-12, 30)
    a1.set_xlabel("sweep k")
    a1.set_ylabel("‖V_k − V*‖∞")
    a1.legend(frameon=False, fontsize=9)
    style(a1, "Value iteration error, with γᵏ dashed")
    a2.hist(ratios, bins=80, color=BLUE)
    a2.axvline(0.9, color=PINK, lw=2)
    a2.set_xlabel("‖TV − TU‖∞ / ‖V − U‖∞")
    a2.set_ylabel("random pairs")
    style(a2, f"Contraction check, γ = 0.9: max {ratios.max():.6f} over {len(ratios):,} pairs")
    fig.tight_layout()
    fig.savefig(RESULTS / "contraction.png", dpi=150)
    plt.close(fig)

    # 2. Cliff walking ------------------------------------------------------------------------------
    print("cliff walking")
    cliff = cliff_walking()
    cliff_data = {}
    for method in ("q-learning", "sarsa", "expected-sarsa"):
        out = run(cliff, method, episodes=500, seeds=SEEDS, visits_last=50)
        b = band(out["returns"], window=10)
        cliff_data[method] = {k: np.round(v, 3).tolist() for k, v in b.items()}
        cliff_data[method]["visits"] = out["visits"].tolist()
        cliff_data[method]["falls"] = out["falls"].tolist()
        late = out["returns"][:, -100:].mean(axis=1)
        metrics.setdefault("cliff", {})[method] = {
            "online_return_last_100": float(late.mean()),
            "ci95": float(1.96 * late.std(ddof=1) / np.sqrt(SEEDS)),
            "falls_last_50_per_episode": float(out["falls"].sum() / (50 * SEEDS)),
        }
    W = 12
    safe = np.zeros(cliff.n_states, int)
    safe[:W] = 1
    safe[[r * W + W - 1 for r in range(3)]] = 2
    policy, V, iters, values = policy_iteration(cliff, policy=safe)
    start = cliff.info["start"]
    metrics["cliff"]["policy_iteration"] = {"iterations": iters, "returns": [float(v[start]) for v in values]}
    cliff_data["policy"] = policy.tolist()
    cliff_data["pi_returns"] = [float(v[start]) for v in values]
    data["cliff"] = cliff_data

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.2, 1]})
    for method, color in (("q-learning", PINK), ("sarsa", BLUE), ("expected-sarsa", GREY)):
        b = cliff_data[method]
        x = np.arange(len(b["mean"])) + 10
        axes[0].plot(x, b["mean"], color=color, lw=1.6, label=method)
        axes[0].fill_between(x, b["lo"], b["hi"], color=color, alpha=0.2, lw=0)
    axes[0].set_ylim(-110, -10)
    axes[0].set_xlabel("episode")
    axes[0].set_ylabel("return per episode (10-episode average)")
    axes[0].legend(frameon=False)
    style(axes[0], "Cliff walking, ε = 0.1, α = 0.5: mean and 95% band, 20 seeds")
    img = np.zeros((4, 12, 3)) + 1
    for method, color in (("q-learning", (0.76, 0.25, 0.05)), ("sarsa", (0.15, 0.39, 0.66))):
        v = np.array(cliff_data[method]["visits"]).reshape(4, 12)
        v = v / v.max()
        for ch in range(3):
            img[..., ch] -= 0.85 * v * (1 - color[ch])
    img[3, 1:11] = (0.2, 0.2, 0.2)
    axes[1].imshow(np.clip(img, 0, 1))
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    style(axes[1], "Where they walk, last 50 episodes (orange Q, blue SARSA)")
    fig.tight_layout()
    fig.savefig(RESULTS / "cliff.png", dpi=150)
    plt.close(fig)

    # 3. CartPole: REINFORCE and PPO over 20 seeds ---------------------------------------------------
    print("cartpole (20 seeds each, parallel)")
    t = time.time()
    with ProcessPoolExecutor() as ex:
        results = list(ex.map(rl_job, [(n, s) for n in ("reinforce", "ppo", "ppo-bug") for s in range(SEEDS)]))
    cart = {"grid": GRID.tolist()}
    for name in ("reinforce", "ppo", "ppo-bug"):
        C = np.array([r[2] for r in results if r[0] == name])
        mean = np.nanmean(C, axis=0)
        half = 1.96 * np.nanstd(C, axis=0, ddof=1) / np.sqrt(SEEDS)
        cart[name] = {"mean": np.round(mean, 2).tolist(), "lo": np.round(mean - half, 2).tolist(),
                      "hi": np.round(mean + half, 2).tolist(), "runs": np.round(C, 1).tolist()}
        evals = [r[3] for r in results if r[0] == name]
        reach = []
        for row in C:
            hit = np.flatnonzero(row >= 475)
            reach.append(float(GRID[hit[0]]) if len(hit) else None)
        metrics.setdefault("cartpole", {})[name] = {
            "final_greedy_return_mean": float(np.mean(evals)),
            "seeds_solved": int(sum(e >= 475 for e in evals)),
            "steps_to_475_median": float(np.median([r for r in reach if r is not None])) if any(reach) else None,
            "seeds_reaching_475": int(sum(r is not None for r in reach)),
            "auc_mean_return": float(np.nanmean(C)),
        }
    best = max((r for r in results if r[0] == "ppo"), key=lambda r: (r[3], -r[1]))
    cart["policy"] = best[4]
    metrics["cartpole"]["seconds"] = time.time() - t
    agent = reinforce(seed=0, total_steps=15_000)["agent"]
    gs = gradient_samples(agent, episodes=400)
    d = gs["plain"]["mean"] - gs["baseline"]["mean"]
    metrics["baseline"] = {
        "variance_plain": gs["plain"]["variance"], "variance_baseline": gs["baseline"]["variance"],
        "ratio": gs["plain"]["variance"] / gs["baseline"]["variance"],
        "cosine_of_means": float(gs["plain"]["mean"] @ gs["baseline"]["mean"]
                                 / np.linalg.norm(gs["plain"]["mean"]) / np.linalg.norm(gs["baseline"]["mean"])),
        "relative_mean_difference": float(np.linalg.norm(d) / np.linalg.norm(gs["plain"]["mean"])),
    }
    data["cartpole"] = cart

    fig, ax = plt.subplots(figsize=(8, 4))
    labels = {"reinforce": "REINFORCE + baseline", "ppo": "PPO", "ppo-bug": "PPO, bootstrapping through falls"}
    for name, color in (("reinforce", BLUE), ("ppo", PINK), ("ppo-bug", GREY)):
        c = cart[name]
        ax.plot(GRID, c["mean"], color=color, lw=1.8, label=labels[name], ls="--" if name == "ppo-bug" else "-")
        ax.fill_between(GRID, c["lo"], c["hi"], color=color, alpha=0.2, lw=0)
    ax.axhline(500, color=GREY, lw=0.8, ls=":")
    ax.set_xlabel("environment steps")
    ax.set_ylabel("episode return (last 10)")
    ax.legend(frameon=False, loc="lower right")
    style(ax, "CartPole-v1 dynamics, policy nets on project 01's autodiff: mean and 95% band, 20 seeds")
    fig.tight_layout()
    fig.savefig(RESULTS / "cartpole.png", dpi=150)
    plt.close(fig)

    # 4. Off-policy divergence and target networks -------------------------------------------------
    print("Baird's counterexample")
    baird_data = {}
    for K in (0, 50, 100, 200):
        r = baird(steps=60_000, target_every=K, seeds=SEEDS, record_every=500)
        err = np.log10(np.maximum(r["error"], 1e-12))
        baird_data[str(K)] = {"steps": r["steps"].tolist(),
                              "median": np.round(np.median(err, axis=1), 3).tolist(),
                              "lo": np.round(np.percentile(err, 10, axis=1), 3).tolist(),
                              "hi": np.round(np.percentile(err, 90, axis=1), 3).tolist()}
        metrics.setdefault("baird", {})[f"K={K}"] = float(np.median(r["error"][-1]))
    Ks = list(range(0, 401, 5))
    radius = [spectral_radius(refresh_map(K)) for K in Ks]
    per_step = [r ** (1 / max(K, 1)) for K, r in zip(Ks, radius)]
    threshold = next(K for K in range(1, 400) if spectral_radius(refresh_map(K)) < 1)
    metrics["baird"]["radius_K0"] = radius[0]
    metrics["baird"]["threshold_K"] = threshold
    metrics["baird"]["radius_K_inf"] = spectral_radius(refresh_map(20_000))
    metrics["w_2w"] = {"no_target": float(w_2w()[-1]), "target_every_20": float(w_2w(target_every=20)[-1])}
    baird_data["radius"] = {"K": Ks, "radius": radius, "per_step": per_step, "threshold": threshold}
    data["baird"] = baird_data

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for K, color in (("0", PINK), ("50", "#e8a33d"), ("100", BLUE), ("200", INK)):
        b = baird_data[K]
        label = "live weights" if K == "0" else f"target net, refresh every {K}"
        a1.plot(b["steps"], b["median"], color=color, lw=1.6, label=label)
        a1.fill_between(b["steps"], b["lo"], b["hi"], color=color, alpha=0.15, lw=0)
    a1.set_ylim(-12, 25)
    a1.set_xlabel("update")
    a1.set_ylabel("log₁₀ RMS value error")
    a1.legend(frameon=False, fontsize=9)
    style(a1, "Baird's counterexample, off-policy TD(0), 20 seeds")
    a2.plot(Ks, radius, color=INK, lw=1.6)
    a2.axhline(1, color=PINK, lw=1)
    a2.axhline(0.99, color=GREY, lw=0.8, ls="--")
    a2.axvline(threshold, color=PINK, lw=0.8, ls=":")
    a2.set_xlabel("refresh interval K")
    a2.set_ylabel("spectral radius of one phase")
    style(a2, f"Exact phase map: contracts once K ≥ {threshold}, tends to γ")
    fig.tight_layout()
    fig.savefig(RESULTS / "baird.png", dpi=150)
    plt.close(fig)

    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (DATA / "results.json").write_text(json.dumps(data, separators=(",", ":")))
    print(json.dumps(metrics, indent=1))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
