"""Every number in the README and on the page comes from this script.

    python3 scripts/analyze.py            # full run (a few minutes)
    python3 scripts/analyze.py --quick    # fewer seeds, for checking the script itself

Writes results/metrics.json, data/web/metrics.json, data/web/digits.json and the plots in results/.
SciPy (HiGHS) and scikit-learn (libsvm) are used here only as referees.
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.optimize import linprog  # noqa: E402

from lp import ipm, simplex  # noqa: E402
from lp.certify import certify_optimal  # noqa: E402
from lp.problems import beale, klee_minty, random_lp, stigler, transport_lp  # noqa: E402
from lp.svm import train  # noqa: E402
from lp.transport import TransportOperator, certify_transport, image_transport  # noqa: E402

QUICK = "--quick" in sys.argv
RESULTS = ROOT / "results"
WEB = ROOT / "data" / "web"
MNIST = ROOT.parent / "01-autodiff-engine" / "data"


def timed(f, *a, **k):
    t = time.perf_counter()
    out = f(*a, **k)
    return out, time.perf_counter() - t


def stats(v):
    v = np.asarray(v, dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "min": float(v.min()), "max": float(v.max())}


# ------------------------------------------------------------------------------------------------ problems


def diet_metrics():
    lp, d = stigler()
    std, rec = lp.to_standard(exact=True)
    out = {"rules": {}}
    for rule in simplex.RULES:
        r, t = timed(simplex.solve, std.A, std.b, std.c, rule=rule)
        cert = certify_optimal(std.A, std.b, std.c, r.x, r.y)
        out["rules"][rule] = {"pivots": r.n_pivots, "phase1": r.phase1_pivots, "seconds": t, "certified_exact": cert.valid and cert.exact}
    out["cost_day_exact"] = str(r.objective)
    out["cost_year"] = float(r.objective) * 365
    out["foods"] = {lp.names[j]: float(v) * 365 for j, v in enumerate(rec.x(r.x)) if v}
    out["shadow_prices"] = {n: float(v) for n, v in zip(lp.row_names, rec.duals(r.y))}
    fs = std.floating()
    ri, t = timed(ipm.solve, fs.A, fs.b, fs.c)
    out["ipm"] = {
        "iterations": ri.iterations,
        "seconds": t,
        "cost_year": ri.objective * 365,
        "history": [{"k": h.k, "mu": h.mu, "pres": h.primal_res, "dres": h.dual_res, "gap": h.gap, "pobj": h.pobj, "dobj": h.dobj} for h in ri.history],
    }
    ri_raw = ipm.solve(fs.A, fs.b, fs.c, scale=False)
    out["ipm_unscaled_iterations"] = ri_raw.iterations
    ref = linprog(np.ones(len(lp.c)), A_ub=-np.array(lp.A, dtype=float), b_ub=-np.array(lp.b, dtype=float), method="highs")
    out["highs_cost_year"] = ref.fun * 365
    out["abs_diff_vs_highs"] = abs(float(r.objective) - ref.fun)
    return out


def transport_metrics():
    lp = transport_lp()
    std, rec = lp.to_standard(exact=True)
    r = simplex.solve(std.A, std.b, std.c, rule="bland")
    cert = certify_optimal(std.A, std.b, std.c, r.x, r.y)
    return {
        "cost_exact": str(r.objective),
        "cost": float(r.objective),
        "shipments": {n: float(v) for n, v in zip(lp.names, rec.x(r.x)) if v},
        "prices": {n: float(v) for n, v in zip(lp.row_names, rec.duals(r.y))},
        "certified_exact": cert.valid and cert.exact,
        "pivots": r.n_pivots,
    }


def beale_metrics():
    std, _ = beale().to_standard(exact=True)
    out = {}
    for rule in simplex.RULES:
        r = simplex.solve(std.A, std.b, std.c, rule=rule)
        out[rule] = {"status": r.status, "pivots": r.n_pivots, "objective": None if r.objective is None else str(r.objective)}
    return out


def klee_minty_metrics(n_max):
    rows = []
    for n in range(1, n_max + 1):
        exact = n <= 8
        std, rec = klee_minty(n).to_standard(exact=exact)
        row = {"n": n, "vertices": 2**n}
        for rule in simplex.RULES:
            if rule == "bland" and n > 18:
                continue
            r, t = timed(simplex.solve, std.A, std.b, std.c, rule=rule, max_pivots=10**7)
            assert r.status == "optimal" and abs(float(rec.objective(r.objective)) - 5**n) < 1e-6 * 5**n
            row[rule] = r.n_pivots
            row[rule + "_seconds"] = t
        fs = std.floating()
        ri = ipm.solve(fs.A, fs.b, fs.c)
        assert ri.status == "optimal"
        row["ipm"] = ri.iterations
        rows.append(row)
        print(f"  Klee–Minty n={n}: {row}")
    return rows


def random_metrics(sizes, seeds, bland_max):
    rows = []
    for m in sizes:
        n = 2 * m
        piv = {r: [] for r in simplex.RULES}
        secs = {r: [] for r in simplex.RULES}
        its, isecs, hsecs, diffs = [], [], [], []
        certs = 0
        for seed in range(seeds):
            A, b, c = random_lp(m, n, 1000 * m + seed)
            ref, th = timed(linprog, c, A_eq=A, b_eq=b, bounds=(0, None), method="highs")
            hsecs.append(th)
            for rule in simplex.RULES:
                if rule == "bland" and m > bland_max:
                    continue
                r, t = timed(simplex.solve, A, b, c, rule=rule)
                assert r.status == "optimal"
                piv[rule].append(r.n_pivots)
                secs[rule].append(t)
                diffs.append(abs(r.objective - ref.fun) / (1 + abs(ref.fun)))
            ri, t = timed(ipm.solve, A, b, c)
            its.append(ri.iterations)
            isecs.append(t)
            diffs.append(abs(ri.objective - ref.fun) / (1 + abs(ref.fun)))
            certs += certify_optimal(A, b, c, ri.x, ri.y).valid
        row = {"m": m, "n": n, "seeds": seeds, "ipm": stats(its), "ipm_seconds": stats(isecs), "highs_seconds": stats(hsecs),
               "max_rel_diff_vs_highs": float(max(diffs)), "ipm_certified": certs}
        for rule in simplex.RULES:
            if piv[rule]:
                row[rule] = stats(piv[rule])
                row[rule + "_seconds"] = stats(secs[rule])
        rows.append(row)
        print(f"  random m={m}: ipm {row['ipm']['mean']:.1f} it, dantzig {row['dantzig']['mean']:.0f} pivots, diff {row['max_rel_diff_vs_highs']:.1e}")
    return rows


# ------------------------------------------------------------------------------------------------ MNIST transport


def _idx(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    dims = data[3]
    shape = [int.from_bytes(data[4 + 4 * i : 8 + 4 * i], "big") for i in range(dims)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * dims).reshape(shape)


def export_digits(per_class=3):
    X = _idx(MNIST / "t10k-images-idx3-ubyte.gz")
    Y = _idx(MNIST / "t10k-labels-idx1-ubyte.gz")
    digits = []
    for k in range(10):
        for i in np.flatnonzero(Y == k)[:per_class]:
            digits.append({"label": int(k), "test_index": int(i), "pixels": X[i].ravel().tolist()})
    WEB.mkdir(parents=True, exist_ok=True)
    (WEB / "digits.json").write_text(json.dumps({"source": "MNIST test set (LeCun, Cortes, Burges), first images of each class", "digits": digits}, separators=(",", ":")))
    return digits


def transport_digit_metrics(digits, pairs):
    rows = []
    for s, t in pairs:
        a_img = np.array(digits[s]["pixels"], dtype=float).reshape(28, 28) / 255
        b_img = np.array(digits[t]["pixels"], dtype=float).reshape(28, 28) / 255
        (res, p, q, a, b, C), secs = timed(image_transport, a_img, b_img)
        cert = certify_transport(a, b, C, res.plan, res.phi, res.psi)
        m, n = C.shape
        A = TransportOperator(m, n).dense()
        ref, th = timed(linprog, C.ravel(), A_eq=A, b_eq=np.concatenate([a, b[:-1]]), bounds=(0, None), method="highs")
        rows.append({"from": digits[s]["label"], "to": digits[t]["label"], "pixels": [m, n], "variables": m * n, "rows": m + n - 1,
                     "iterations": res.iterations, "seconds": secs, "highs_seconds": th, "cost": res.cost, "highs_cost": ref.fun,
                     "rel_diff": abs(res.cost - ref.fun) / ref.fun, "certified": cert["valid"]})
        print(f"  OT {rows[-1]['from']}→{rows[-1]['to']}: {m}×{n}, {res.iterations} it, {secs:.2f}s, diff {rows[-1]['rel_diff']:.1e}")
    return rows


# ------------------------------------------------------------------------------------------------ SVM


def svm_metrics():
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    X, y = load_breast_cancer(return_X_y=True)
    y = np.where(y == 1, 1, -1)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    gamma = 1 / (Xtr.shape[1] * Xtr.var())
    rows = []
    for kind in ("linear", "rbf"):
        for C in (0.1, 1.0, 10.0):
            m, t = timed(train, Xtr, ytr, C=C, kind=kind, gamma=gamma)
            s, ts = timed(SVC(C=C, kernel=kind, gamma=gamma, tol=1e-10).fit, Xtr, ytr)
            a = np.zeros(len(ytr))
            a[s.support_] = np.abs(s.dual_coef_[0])
            K = Xtr @ Xtr.T if kind == "linear" else np.exp(-gamma * ((Xtr[:, None] - Xtr[None]) ** 2).sum(2))
            Q = (ytr[:, None] * ytr[None]) * K
            rows.append({
                "kernel": kind, "C": C, "status": m.status, "iterations": m.iterations, "seconds": t, "libsvm_seconds": ts,
                "dual": m.dual_objective, "libsvm_dual": float(a.sum() - 0.5 * a @ Q @ a),
                "max_decision_diff": float(np.abs(m.decision(Xte) - s.decision_function(Xte)).max()),
                "accuracy": float((m.predict(Xte) == yte).mean()), "libsvm_accuracy": float((s.predict(Xte) == yte).mean()),
                "support": int(len(m.support)), "libsvm_support": int(len(s.support_)),
            })
            print(f"  SVM {kind} C={C}: {rows[-1]['iterations']} it, dual {m.dual_objective:.6f} vs {rows[-1]['libsvm_dual']:.6f}")
    return {"dataset": "Wisconsin diagnostic breast cancer (scikit-learn copy), 70/30 split, standardized", "train": len(ytr), "test": len(yte),
            "gamma": gamma, "rows": rows}


# ------------------------------------------------------------------------------------------------ plots


def plot_all(M):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    green, blue, red, grey = "#1c7553", "#2a4e9b", "#8e2c3e", "#6b7377"

    km = M["klee_minty"]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    n = [r["n"] for r in km]
    ax.semilogy(n, [2 ** k - 1 for k in n], color=grey, lw=1, ls="--", label="2ⁿ − 1")
    ax.semilogy(n, [r["dantzig"] for r in km], "o-", color=red, label="largest coefficient (Dantzig)")
    ax.semilogy([r["n"] for r in km if "bland" in r], [r["bland"] for r in km if "bland" in r], "s-", color=green, label="Bland")
    ax.semilogy(n, [max(r["steepest"], 0.8) for r in km], "^-", color=grey, label="steepest edge")
    ax.semilogy(n, [r["ipm"] for r in km], "D-", color=blue, label="interior point (iterations)")
    ax.set_xlabel("dimension n")
    ax.set_ylabel("pivots / iterations")
    ax.set_title("Klee–Minty cube")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "klee_minty.png", dpi=150)
    plt.close(fig)

    rl = M["random"]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    m = [r["m"] for r in rl]
    for rule, col, mk in (("dantzig", red, "o"), ("bland", green, "s"), ("steepest", grey, "^")):
        rows = [r for r in rl if rule in r]
        mu = np.array([r[rule]["mean"] for r in rows])
        sd = np.array([r[rule]["sd"] for r in rows])
        ax.loglog([r["m"] for r in rows], mu, mk + "-", color=col, label=f"simplex, {rule}")
        ax.fill_between([r["m"] for r in rows], mu - sd, mu + sd, color=col, alpha=0.15)
    mu = np.array([r["ipm"]["mean"] for r in rl])
    sd = np.array([r["ipm"]["sd"] for r in rl])
    ax.loglog(m, mu, "D-", color=blue, label="interior point")
    ax.fill_between(m, mu - sd, mu + sd, color=blue, alpha=0.15)
    ax.set_xlabel("constraints m (variables n = 2m)")
    ax.set_ylabel("pivots / iterations (mean ± sd)")
    ax.set_title(f"Random feasible LPs, {rl[0]['seeds']} seeds per size")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "random_lp.png", dpi=150)
    plt.close(fig)

    h = M["diet"]["ipm"]["history"]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    k = [r["k"] for r in h]
    ax.semilogy(k, [r["gap"] for r in h], "o-", color=blue, label="relative duality gap")
    ax.semilogy(k, [max(r["pres"], 1e-17) for r in h], "s-", color=green, label="primal residual ‖Ax − b‖")
    ax.semilogy(k, [max(r["dres"], 1e-17) for r in h], "^-", color=red, label="dual residual ‖Aᵀy + s − c‖")
    ax.semilogy(k, [r["mu"] for r in h], color=grey, ls="--", label="μ = xᵀs / n")
    ax.set_xlabel("iteration")
    ax.set_title("Mehrotra predictor–corrector on Stigler's diet")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "duality_gap.png", dpi=150)
    plt.close(fig)


def test_summary():
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-W", "ignore", str(ROOT / "tests")], capture_output=True, text=True, cwd=ROOT)
    last = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr
    return last


def main():
    RESULTS.mkdir(exist_ok=True)
    M = {}
    print("diet")
    M["diet"] = diet_metrics()
    M["transport"] = transport_metrics()
    M["beale"] = beale_metrics()
    print("Klee–Minty")
    M["klee_minty"] = klee_minty_metrics(10 if QUICK else 16)
    print("random LPs")
    M["random"] = random_metrics([5, 10, 20, 40, 80] if QUICK else [5, 10, 20, 40, 80, 160, 320], 4 if QUICK else 20, 80 if QUICK else 160)
    print("transport between digits")
    digits = export_digits()
    pairs = [(9, 24), (3, 0), (21, 15), (6, 27), (12, 18)] if not QUICK else [(9, 24)]
    M["digits"] = transport_digit_metrics(digits, pairs)
    print("SVM")
    M["svm"] = svm_metrics()
    M["tests"] = test_summary()
    print(M["tests"])
    (RESULTS / "metrics.json").write_text(json.dumps(M, indent=1))
    web = {k: M[k] for k in ("diet", "transport", "beale", "klee_minty", "random", "digits", "svm", "tests")}
    (WEB / "metrics.json").write_text(json.dumps(web, separators=(",", ":")))
    plot_all(M)


if __name__ == "__main__":
    main()
