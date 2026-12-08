"""Every number on the page. Writes results/metrics.json, results/analyze.log and data/web/metrics.json.

The nine cylinder runs dominate the time (several minutes); they run in parallel on up to four processes.
`--quick` skips them and keeps the cylinder results from the last full run.
"""

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flow import analysis as an  # noqa: E402

log_lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


def main(quick=False):
    t0 = time.time()
    M = {}

    # ------------------------------------------------------------ stable fluids
    p = an.projection_check()
    M["projection"] = p
    for k in ("periodic", "box"):
        r = p[k]
        log(f"projection ({k}): max |div| {r['div_before']:.2e} -> {r['div_after']:.1e}; "
            f"applied twice changes it by {r['idempotent']:.1e}; energy {r['energy_before']:.4f} -> {r['energy_after']:.4f}")
    log(f"  periodic: kept and removed parts orthogonal to {abs(p['periodic']['orthogonality']):.1e}")
    log(f"  central-difference divergence of a smooth projected field: {p['fd_divergence_smooth']:.2e} of max |u|")

    s = an.unconditional_stability()
    M["stability"] = s
    log(f"stability: CFL {s['cfl']}, {len(s['energy']) - 1} steps, largest energy rise {s['max_rise']:.1e}, "
        f"energy {s['energy'][0]:.4f} -> {s['energy'][-1]:.4f}")

    a = an.advection_order()
    M["advection"] = a
    for r in a["rows"]:
        log(f"  advect {r['scheme']:21s} n={r['n']:4d}  max error {r['err']:.2e}")
    log("advection orders:", {k: round(v, 2) for k, v in a["order"].items()})

    nv = an.numerical_viscosity()
    M["numerical_viscosity"] = nv
    for r in nv["grid"]:
        log(f"  Taylor–Green {r['scheme']:21s} n={r['n']:4d} CFL {r['cfl']}: numerical viscosity {r['nu_num']:.3e}")
    for r in nv["time"]:
        log(f"  Taylor–Green {r['scheme']:21s} n=128 CFL {r['cfl']:<5}: numerical viscosity {r['nu_num']:.3e}")
    log("order in h:", {k: round(v, 2) for k, v in nv["order_h"].items()},
        " order in dt:", {k: round(v, 2) for k, v in nv["order_dt"].items()})
    w = nv["with_viscosity"]
    log(f"with nu = 0.01: effective {w['nu_eff']:.5f}, excess {w['nu_num']:.2e}")

    # ------------------------------------------------------------ lattice Boltzmann
    ps = an.poiseuille_sweep()
    M["poiseuille"] = ps
    for r in ps["rows"]:
        log(f"Poiseuille tau={r['tau']:.4f}: max rel error {r['rel_err']:.2e}, slip {r['slip']:+.4e} "
            f"(formula {r['slip_pred']:+.4e}), shape error after slip {r['shape_err']:.1e}")

    tg = an.lbm_taylor_green()
    M["lbm_taylor_green"] = tg
    for r in tg["rows"]:
        log(f"LBM Taylor–Green n={r['n']:4d} tau={r['tau']:.2f}: nu {r['nu_measured']:.5f} vs {r['nu']:.5f} ({r['rel']:+.2%})")

    M["cavity"] = []
    for n in (64, 128):
        c = an.cavity(n)
        M["cavity"].append(c)
        log(f"cavity n={n}: {c['steps']} steps, max |u - Ghia| {c['max_err']:.4f}, rms {c['rms_err']:.4f}, "
            f"vortex centre ({c['vortex'][0]:.4f}, {c['vortex'][1]:.4f}), psi min {c['psi_min']:.5f}")
    M["ghia"] = {"y": an.GHIA_Y.tolist(), "u": an.GHIA_U.tolist()}

    # ------------------------------------------------------------ cylinder
    cache = ROOT / "results" / "metrics.json"
    if quick and cache.exists():
        M["cylinder"] = json.loads(cache.read_text())["cylinder"]
        log("cylinder: kept from the last full run")
    else:
        with Pool(4) as pool:
            M["cylinder"] = pool.map(an._cylinder_case, an.CYLINDER_CASES)
    for c in M["cylinder"]:
        log(f"cylinder D={c['diameter']:2d} Re={c['re']:5.1f} width {c['width']:2d}D upstream {c['upstream']:4.1f}D "
            f"tau {c['tau']:.4f}: St {c['st']:.4f} vs Williamson {c['st_ref']:.4f} ({c['st'] / c['st_ref'] - 1:+.1%}), "
            f"Cd {c['cd']:.3f}, Cl amplitude {c['cl_amp']:.3f}, {c['periods']} periods")

    M["seconds"] = round(time.time() - t0, 1)
    log(f"done in {M['seconds']} s")

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "data" / "web").mkdir(parents=True, exist_ok=True)
    text = json.dumps(M, indent=1, default=float)
    (ROOT / "results" / "metrics.json").write_text(text)
    (ROOT / "results" / "analyze.log").write_text("\n".join(log_lines) + "\n")
    (ROOT / "data" / "web" / "metrics.json").write_text(json.dumps(M, default=float))


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
