"""Build the web data and measure everything the README reports.

    python3 -u scripts/analyze.py

Writes data/web/*.json and terrain.png for the page, results/metrics.json, and the figures in results/.
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from route import flood, search, trips, tsp  # noqa: E402
from route.ch import ContractionHierarchy  # noqa: E402
from route.graph import build, to_dict  # noqa: E402
from route.osm import load, segments  # noqa: E402
from route.places import DEFAULT_TRIP, HOSPITAL, PLACES  # noqa: E402

RAW = ROOT / "data" / "raw"
WEB = ROOT / "data" / "web"
OUT = ROOT / "results"
METHODS = ["dijkstra", "astar", "bidirectional", "ch"]
LABEL = {"dijkstra": "Dijkstra", "astar": "A*", "bidirectional": "Bidirectional", "ch": "Contraction hierarchy"}
EVENTS = {  # Key West station datums and flood levels (NOAA 8724580), in metres above MLLW
    "Mean higher high water": 1.941 - 1.390,
    "NWS minor flooding": 2.276 - 1.390,
    "NWS moderate flooding": 2.429 - 1.390,
    "NWS major flooding": 2.581 - 1.390,
    "Hurricane Wilma, 24 Oct 2005 (record)": 2.897 - 1.390,
}


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def summary(xs):
    xs = sorted(xs)
    return {"mean": statistics.fmean(xs), "median": statistics.median(xs), "p90": xs[int(0.9 * (len(xs) - 1))]}


# ------------------------------------------------------------------------------------------- benchmarks


def benchmark(g, ch, pairs):
    rows = {m: {"settled": [], "ms": []} for m in METHODS}
    km, mismatches = [], 0
    for a, b in pairs:
        res = {m: search.route(g, a, b, m, ch=ch) for m in METHODS}
        best = res["dijkstra"].cost
        for m, r in res.items():
            rows[m]["settled"].append(r.settled)
            rows[m]["ms"].append(r.seconds * 1000)
            mismatches += abs(r.cost - best) > 1e-6
        km.append(float(sum(g.length[s] for s in res["dijkstra"].path)) / 1000)
    out = {m: {"settled": summary(v["settled"]), "ms": summary(v["ms"])} for m, v in rows.items()}
    base = out["dijkstra"]
    for m in METHODS:
        out[m]["settled_speedup"] = base["settled"]["mean"] / out[m]["settled"]["mean"]
        out[m]["time_speedup"] = base["ms"]["mean"] / out[m]["ms"]["mean"]
    out["queries"] = len(pairs)
    out["cost_mismatches"] = mismatches
    return out, rows, km


def weighted_astar(g, pairs):
    out = {}
    for scale in (1.0, 1.25, 1.5, 2.0, 3.0):
        gaps, settled = [], []
        for a, b in pairs:
            exact = search.route(g, a, b).cost
            r = search.astar(g, g.sources(a), g.targets(b), b, scale=scale)
            gaps.append(r.cost / exact - 1 if exact > 0 else 0)
            settled.append(r.settled)
        out[str(scale)] = {"mean_gap": statistics.fmean(gaps), "max_gap": max(gaps),
                           "suboptimal": sum(x > 1e-9 for x in gaps) / len(gaps), "settled": statistics.fmean(settled)}
    return out


# ------------------------------------------------------------------------------------------- trips


def tsp_study(g, ch, rng):
    nodes = list(g._usable)
    out = {}
    for n in range(4, 16):
        gaps = {"nearest": [], "two_opt": [], "local": []}
        times = {"exact": [], "local": []}
        for _ in range(40 if n <= 12 else 20):
            stops = rng.sample(nodes, n)
            D = trips.table(g, stops, ch)
            t = time.perf_counter()
            opt, _ = tsp.held_karp(D, "loop")
            times["exact"].append(time.perf_counter() - t)
            nn = tsp.nearest_neighbour(D, "loop")
            gaps["nearest"].append(tsp.tour_cost(D, nn) / opt - 1)
            gaps["two_opt"].append(tsp.tour_cost(D, tsp.two_opt(D, nn)) / opt - 1)
            t = time.perf_counter()
            c, _ = tsp.heuristic(D, "loop")
            times["local"].append(time.perf_counter() - t)
            gaps["local"].append(c / opt - 1)
        out[n] = {k: {"mean": statistics.fmean(v), "max": max(v), "optimal": sum(x < 1e-9 for x in v) / len(v)}
                  for k, v in gaps.items()}
        out[n]["ms"] = {k: 1000 * statistics.fmean(v) for k, v in times.items()}
        log(f"  tsp n={n}: local search mean gap {100 * out[n]['local']['mean']:.2f}%, exact {out[n]['ms']['exact']:.1f} ms")
    big = {}
    for n in (20, 30, 50):
        stops = rng.sample(nodes, n)
        D = trips.table(g, stops, ch)
        single, _ = tsp.heuristic(D, "loop")
        best, _ = tsp.heuristic(D, "loop", restarts=40, seed=1)
        big[n] = {"single": single, "best_of_41": best, "gap_to_best": single / best - 1}
    return out, big


# ------------------------------------------------------------------------------------------- flooding


def flood_study(g, levels, rng):
    nodes = list(g._usable)
    pairs = [(rng.choice(nodes), rng.choice(nodes)) for _ in range(150)]
    dry = {p: search.route(g, *p).cost for p in pairs}
    hospital = g.snap(*PLACES[HOSPITAL])
    sources = {name: g.snap(*xy) for name, xy in PLACES.items() if name != HOSPITAL}
    events = [round(float(flood.mllw_to_navd88(h)), 3) for h in EVENTS.values()]
    waters = np.unique(np.concatenate([np.round(np.arange(-0.10, 1.101, 0.02), 3), events]))
    total = float(np.sum(g.length[g.orig == np.arange(g.n)]))
    curve = []
    for w in waters:
        closed = np.asarray(levels) <= w
        wet = g.restrict(~closed)
        ok, detour = 0, []
        for (a, b), c in dry.items():
            r = search.route(wet, a, b, "bidirectional")
            if r.found:
                ok += 1
                if c > 0:
                    detour.append(r.cost / c)
        reach = sum(search.route(wet, s, hospital, "bidirectional").found for s in sources.values())
        curve.append({
            "navd88": float(w), "mllw": float(flood.navd88_to_mllw(w)),
            "closed_length": float(np.sum(g.length[closed & (g.orig == np.arange(g.n))]) / total),
            "connected": ok / len(pairs), "detour": statistics.fmean(detour) if detour else None,
            "hospital_reachable": reach / len(sources),
        })
    return curve


def default_trip_vs_water(g, levels):
    a, b = (g.snap(*PLACES[p]) for p in DEFAULT_TRIP)
    rows = []
    for w in np.round(np.arange(-0.10, 1.101, 0.01), 3):
        closed = np.asarray(levels) <= w
        r = search.route(g.restrict(~closed), a, b, "bidirectional")
        rows.append({"navd88": float(w), "minutes": r.cost / 60 if r.found else None})
    return rows


# ------------------------------------------------------------------------------------------- web data


def near_streets(grid, graphs, r0, c0, shape, metres=250):
    """Cells within roughly `metres` of a street. Offshore the terrain tiles hold coarse, noisy bathymetry that
    reads as low land, so the picture shows land only near streets. Display only: closures use the full grid."""
    near = np.zeros(shape, bool)
    for g in graphs:
        pts = np.concatenate([g.geometry[s] for s in range(g.n)])
        rows, cols = grid.cell(pts[:, 0], pts[:, 1])
        rows, cols = np.asarray(rows) - r0, np.asarray(cols) - c0
        ok = (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])
        near[rows[ok], cols[ok]] = True
    for _ in range(int(metres / grid.cell_size())):
        grown = near.copy()
        grown[1:] |= near[:-1]
        grown[:-1] |= near[1:]
        grown[:, 1:] |= near[:, :-1]
        grown[:, :-1] |= near[:, 1:]
        near = grown
    return near


def terrain_png(grid, graph, path_png, margin=0.004, graphs=()):
    from PIL import Image

    lat_lo, lat_hi = graph.lat.min() - margin, graph.lat.max() + margin
    lon_lo, lon_hi = graph.lon.min() - margin, graph.lon.max() + margin
    (r0, c0), (r1, c1) = (np.array(grid.cell(lat_hi, lon_lo)).ravel(), np.array(grid.cell(lat_lo, lon_hi)).ravel())
    spill = grid.spill[r0 : r1 + 1, c0 : c1 + 1].copy()
    elev = grid.elev[r0 : r1 + 1, c0 : c1 + 1].copy()
    far = ~near_streets(grid, graphs or [graph], r0, c0, spill.shape)
    spill[far] = np.minimum(spill[far], -1.0)
    elev[far] = np.minimum(elev[far], -1.0)
    s = np.clip(np.round(spill * 100) + 1000, 0, 65535).astype(np.uint16)  # centimetres, offset 10 m
    e = np.clip(np.round((elev + 2) * 20), 0, 255).astype(np.uint8)  # 5 cm steps from -2 m
    img = np.stack([(s >> 8).astype(np.uint8), (s & 255).astype(np.uint8), e, np.full_like(e, 255)], axis=-1)
    Image.fromarray(img, "RGBA").save(path_png, optimize=True)
    lon_w, lat_n = flood.lonlat_of(grid.px0 + c0, grid.py0 + r0, grid.z)
    lon_e, lat_s = flood.lonlat_of(grid.px0 + c1 + 1, grid.py0 + r1 + 1, grid.z)
    return {"bounds": [[float(lat_s), float(lon_w)], [float(lat_n), float(lon_e)]], "width": int(e.shape[1]),
            "height": int(e.shape[0]), "spill": "R*256+G = centimetres + 1000", "elev": "B / 20 - 2 metres",
            "cell_m": grid.cell_size()}


def predicted_highs(days=365):
    """Daily highest tide for the next year at Key West, from project 19's harmonic model."""
    tide_root = ROOT.parent / "19-tide-predictor"
    sys.path.insert(0, str(tide_root))
    from tides.cli import load_model
    from tides.extrema import find_extrema
    from tides.timeutil import parse_noaa_times, to_datetime64

    model, station = load_model(tide_root / "results" / "key_west_constants.json")
    offset = float(station.get("utc_offset") or 0)
    start = parse_noaa_times(["2026-11-23 00:00"])[0] - offset
    out = []
    for d in range(days):
        t0 = start + 24 * d
        highs = [(t, h) for t, h, k in find_extrema(model, t0, t0 + 24) if k == "H"]
        if not highs:
            continue
        t, h = max(highs, key=lambda x: x[1])
        out.append({"date": str(to_datetime64(t0 + offset))[:10], "time": str(to_datetime64(t + offset))[11:16],
                    "mllw": round(float(h), 3)})
    return out


# ------------------------------------------------------------------------------------------- figures


def figures(metrics, kw_rows, kw_km, miami, miami_rows, miami_km, curve, tsp_res, search_spaces):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"dijkstra": "#4a5560", "astar": "#d18b00", "bidirectional": "#2f6db5", "ch": "#00733f"}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, rows, km, title in ((axes[0], kw_rows, kw_km, "Key West, car"), (axes[1], miami_rows, miami_km, "Miami, car")):
        for m in METHODS:
            ax.scatter(km, rows[m]["settled"], s=6, alpha=0.5, color=colors[m], label=LABEL[m])
        ax.set_yscale("log")
        ax.set_xlabel("trip length (km)")
        ax.set_ylabel("road segments settled")
        ax.set_title(title)
    axes[0].legend(markerscale=3)
    fig.tight_layout()
    fig.savefig(OUT / "settled.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    g, settled, path = search_spaces
    for ax, m in zip(axes, METHODS):
        for s in range(0, g.n, 1):
            if g.orig[s] == s and (g.twin[s] < 0 or s < g.twin[s]):
                pts = g.geometry[s]
                ax.plot(pts[:, 1], pts[:, 0], color="#c9cfd3", lw=0.3)
        for s in settled[m]:
            pts = g.geometry[abs(s) if s >= 0 else -s - 1]
            ax.plot(pts[:, 1], pts[:, 0], color=colors[m], lw=0.8)
        for s in path:
            pts = g.geometry[s]
            ax.plot(pts[:, 1], pts[:, 0], color="#111", lw=1.8)
        ax.set_title(f"{LABEL[m]}: {len(settled[m]):,} settled")
        ax.set_aspect(1 / math.cos(math.radians(25.77)))
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "search_spaces.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ns = sorted(int(n) for n in tsp_res)
    for key, label, c in (("nearest", "nearest neighbour", "#a0a7ad"), ("two_opt", "+ 2-opt", "#2f6db5"),
                          ("local", "+ 2-opt and Or-opt", "#00733f")):
        ax.plot(ns, [100 * tsp_res[n][key]["mean"] for n in ns], "o-", color=c, label=label)
    ax.set_xlabel("stops")
    ax.set_ylabel("mean gap to Held–Karp optimum (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "tsp_gap.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    w = [r["mllw"] for r in curve]
    ax.plot(w, [100 * r["closed_length"] for r in curve], color="#2f6db5", label="road length closed")
    ax.plot(w, [100 * r["connected"] for r in curve], color="#00733f", label="random trips still possible")
    ax.plot(w, [100 * r["hospital_reachable"] for r in curve], color="#c8102e", label="landmarks that can reach the hospital")
    for name, h in EVENTS.items():
        ax.axvline(h, color="#888", lw=0.8, ls="--")
        ax.text(h, 101, name.split(",")[0], rotation=90, fontsize=7, va="bottom", ha="right")
    ax.set_xlabel("water level at Key West (m above MLLW)")
    ax.set_ylabel("%")
    ax.set_ylim(0, 100)
    ax.legend(loc="center left")
    fig.tight_layout()
    fig.savefig(OUT / "flood.png", dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------------------------------- main


def main():
    WEB.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    rng = random.Random(20)
    metrics = {}

    log("terrain and priority flood")
    grid = flood.Grid.from_tiles(RAW / "terrarium")
    t = time.perf_counter()
    grid.flood_fill()
    metrics["flood_fill_seconds"] = time.perf_counter() - t
    metrics["terrain_cells"] = int(grid.elev.size)

    kw = load(str(RAW / "keywest.json"))
    graphs, hierarchies, closures = {}, {}, {}
    for profile in ("car", "bike", "walk"):
        log(f"Key West {profile}: graph, hierarchy, closures")
        g = build(segments(kw, profile))
        ch = ContractionHierarchy(g)
        levels = flood.closure_levels(g, grid)
        graphs[profile], hierarchies[profile], closures[profile] = g, ch, levels
        metrics[f"keywest_{profile}"] = {
            "intersections": len(g.lat), "states": g.n, "turns": g.m, "restricted_turns": g.restricted_turns,
            "banned_sequences": g.banned_sequences, "ch_seconds": ch.seconds, "shortcuts": ch.shortcuts,
            "km": float(np.sum(g.length[(g.orig == np.arange(g.n)) & ((g.twin < 0) | (np.arange(g.n) < g.twin))]) / 1000),
        }
        data = {"graph": to_dict(g), "ch": ch.to_dict(),
                "closure": [None if not math.isfinite(x) else round(float(x), 3) for x in levels]}
        (WEB / f"{profile}.json").write_text(json.dumps(data, separators=(",", ":")))
    metrics["terrain"] = terrain_png(grid, graphs["car"], WEB / "terrain.png", graphs=list(graphs.values()))

    log("predicted high tides from project 19")
    highs = predicted_highs()
    (WEB / "tides.json").write_text(json.dumps({
        "highs": highs, "events": EVENTS, "navd88_above_mllw": flood.NAVD88_ABOVE_MLLW,
        "places": PLACES, "default_trip": DEFAULT_TRIP, "hospital": HOSPITAL,
    }, separators=(",", ":")))
    metrics["highest_predicted"] = max(highs, key=lambda x: x["mllw"])

    g, ch = graphs["car"], hierarchies["car"]
    log("Key West benchmark, 1000 queries")
    nodes = list(g._usable)
    pairs = [(rng.choice(nodes), rng.choice(nodes)) for _ in range(1000)]
    metrics["bench_keywest"], kw_rows, kw_km = benchmark(g, ch, pairs)
    log("weighted A*")
    metrics["weighted_astar"] = weighted_astar(g, pairs[:300])

    log("Miami: graph and hierarchy")
    mg = build(segments(load(str(RAW / "miami.json")), "car"))
    mch = ContractionHierarchy(mg)
    metrics["miami_car"] = {"intersections": len(mg.lat), "states": mg.n, "turns": mg.m, "restricted_turns": mg.restricted_turns,
                            "banned_sequences": mg.banned_sequences, "ch_seconds": mch.seconds, "shortcuts": mch.shortcuts,
                            "skipped_restrictions": mg.skipped_restrictions}
    log("Miami benchmark, 300 queries")
    mnodes = list(mg._usable)
    mpairs = [(rng.choice(mnodes), rng.choice(mnodes)) for _ in range(300)]
    metrics["bench_miami"], m_rows, m_km = benchmark(mg, mch, mpairs)
    far = max(mpairs[:60], key=lambda p: search.route(mg, *p).cost)
    spaces = {m: search.route(mg, *far, m, ch=mch, record=True).order for m in METHODS}
    far_path = search.route(mg, *far).path

    log("multi-stop trips")
    metrics["tsp"], metrics["tsp_large"] = tsp_study(g, ch, rng)

    log("flood sweep")
    curve = flood_study(g, closures["car"], rng)
    metrics["flood_curve"] = curve
    metrics["default_trip_vs_water"] = default_trip_vs_water(g, closures["car"])
    metrics["events"] = {}
    for name, h in EVENTS.items():
        w = flood.mllw_to_navd88(h)
        row = min(curve, key=lambda r: abs(r["navd88"] - w))  # the sweep includes each event level exactly
        closed = closures["car"] <= w
        metrics["events"][name] = {"mllw": h, "navd88": w, "closed_states": int(closed.sum()),
                                   "closed_length": row["closed_length"], "connected": row["connected"],
                                   "hospital_reachable": row["hospital_reachable"]}

    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    log("figures")
    figures(metrics, kw_rows, kw_km, metrics["bench_miami"], m_rows, m_km, curve, metrics["tsp"], (mg, spaces, far_path))
    log("done")


if __name__ == "__main__":
    main()
