"""Every number on the page. Writes results/metrics.json, results/analyze.log and data/web/metrics.json."""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hyper import analysis as an  # noqa: E402
from hyper.surface import Surface  # noqa: E402
from hyper.tiling import build  # noqa: E402

log_lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    log_lines.append(s)


def main():
    t0 = time.time()
    M = {}
    g = an.growth(7, 3, 9)
    M["growth"] = g
    M["growth"]["phi2"] = (3 + 5 ** 0.5) / 2
    flat = []
    for L in range(1, 10):
        rooms = int(np.sum(g["counts"][: L + 1]))
        share, n = an.flat_edge_share(rooms)
        flat.append({"layers": L, "rooms": rooms, "hyperbolic": g["edge_share"][L], "flat": share, "flat_rooms": n})
    M["edge_share"] = flat
    log("rooms by layer", g["counts"])
    log("ratios", [round(r, 5) for r in g["ratios"]], "phi^2 =", round(M["growth"]["phi2"], 5))
    for r in flat:
        log(f"  {r['rooms']:6d} rooms: {r['hyperbolic']:.3f} on the edge, flat disc {r['flat']:.3f}")
    M["other_tilings"] = [an.growth(p, q, 6) for p, q in ((5, 4), (8, 3), (4, 5))]

    area, exact = an.heptagon_area()
    tri = an.random_triangles(400, np.random.default_rng(2))
    M["area"] = {"heptagon": area, "heptagon_exact": exact, "triangle_max_err": float(np.max(np.abs(tri[:, 0] - tri[:, 1]))),
                 "triangles": tri[:60].tolist()}
    log(f"heptagon area {area:.15f} vs pi/3 {exact:.15f}; triangles max |GB - integral| {M['area']['triangle_max_err']:.1e}")

    we = an.walk_exact(9)
    ws = an.walk_speed()
    M["walk"] = {"exact": we, "flat_return": an.flat_walk(9), "speed": ws}
    log("return probability", [f"{x:.2e}" for x in we["return"]])
    log("mean doors from start", [round(x, 3) for x in we["mean_layer"]])
    log(f"hyperbolic escape speed {ws['speed']:.4f} per step")

    ms = an.maze_shapes()
    M["mazes"] = ms
    for r in ms:
        log(f"  {r['algorithm']:11s} {r['world']:10s} dead ends {r['dead_ends']:.3f} junctions {r['junctions']:.3f} "
            f"to the edge {r['to_ring_mean']:.1f} doors (radius {r['radius']:.1f}, x{r['stretch']:.2f})")

    h = an.holonomy_trials()
    wrap = lambda x: np.abs(np.angle(np.exp(1j * x)))  # noqa: E731
    M["holonomy"] = {"loops": len(h), "rule_vs_composed": float(wrap(h[:, 1] - h[:, 2]).max()),
                     "needle_vs_area": float(wrap(h[:, 1] + h[:, 3]).max()),
                     "corner_turn_deg": 180 / 7,
                     "sample": [[float(a), float(np.degrees(np.angle(np.exp(1j * b)))), int(c)] for _, b, _, a, c in h[:300]]}
    log(f"holonomy: {len(h)} loops, rule vs composed {M['holonomy']['rule_vs_composed']:.1e}, "
        f"needle + area {M['holonomy']['needle_vs_area']:.1e}")

    d = an.drift()
    M["drift"] = d
    log("drift (steps, |det-1|, naive error, renormalised error, naive error in hyperbolic distance)")
    for row in d[::4] + [d[-1]]:
        log("  ", row[0], *[f"{x:.1e}" for x in row[1:]])

    surf = []
    for p in (7, 13, 29):
        S = Surface(p)
        e = S.euler()
        e.update(p=p, symmetries=S.order, hurwitz=84 * (e["genus"] - 1))
        surf.append(e)
        log(f"PSL(2,{p}): {e['F']} rooms, {e['E']} edges, {e['V']} corners, chi {e['chi']}, genus {e['genus']}, "
            f"{S.order} symmetries = 84(g-1) = {e['hurwitz']}")
    M["surfaces"] = surf

    T = build(7, 3, 7)
    M["tiling"] = {"r_in": float(T.r_in), "r_out": float(T.r_out)}
    M["seconds"] = time.time() - t0
    log(f"done in {M['seconds']:.1f} s")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "data/web").mkdir(parents=True, exist_ok=True)
    js = json.dumps(M, indent=1)
    (ROOT / "results/metrics.json").write_text(js)
    (ROOT / "data/web/metrics.json").write_text(json.dumps(M))
    (ROOT / "results/analyze.log").write_text("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
