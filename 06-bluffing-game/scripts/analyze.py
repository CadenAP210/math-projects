"""Every number in the README and on the page.

    python3 scripts/analyze.py     (about 2 minutes)

Writes results/metrics.json, results/analyze.log, data/web/metrics.json (what the page reads) and
data/web/strategy.npz (the equilibrium the AI plays).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "15-lp-solver"))

from bluff import analysis as A  # noqa: E402
from bluff import seqform  # noqa: E402
from bluff.cfr import Solver  # noqa: E402
from bluff.game import JACK, KUHN, Game, by_history  # noqa: E402

LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def checkpoints(n, per_decade=10):
    pts = sorted({int(round(x)) for x in np.logspace(0, np.log10(n), per_decade * int(np.log10(n)) + 1)})
    return [p for p in pts if p >= 1]


def convergence(variant, n):
    s = Solver(JACK, variant)
    rows = []
    t0 = time.perf_counter()
    spent = 0.0
    for c in checkpoints(n):
        t = time.perf_counter()
        s.iterate(c - s.iterations)
        spent += time.perf_counter() - t
        rows.append([c, s.exploitability(), spent])
    log(f"  {variant:5s} {n} iterations: exploitability {rows[-1][1]:.2e} chips/hand, {spent:.1f} s training "
        f"({time.perf_counter() - t0:.1f} s with evaluation)")
    return rows


def main():
    out: dict = {}
    t_all = time.perf_counter()

    log("Kuhn poker (known value −1/18 = −0.055556 for the first player)")
    kv, _ = seqform.solve_highs(KUHN)
    k = Solver(KUHN, "cfr+")
    k.iterate(10000)
    out["kuhn"] = {"lp": kv, "cfr": k.value(), "exploitability": k.exploitability()}
    log(f"  LP {kv:.9f}   CFR+ 10k {k.value():.9f}   exploitability {k.exploitability():.1e}")

    log("Convergence on the 13-card game")
    out["convergence"] = {v: convergence(v, 10000) for v in ("cfr", "cfr+", "dcfr")}

    log("Final equilibrium: discounted CFR, 30,000 iterations")
    s = Solver(JACK, "dcfr")
    t = time.perf_counter()
    s.iterate(30000)
    train = time.perf_counter() - t
    eq = s.average_profile()
    expl = s.exploitability(eq)
    value = s.value(eq)
    rec = A.record(s, eq)
    ind = A.indifference(s, eq, rec)
    log(f"  {train:.0f} s; exploitability {expl:.2e} chips/hand; value for the first player {value:.6f}")
    log(f"  indifference: {ind['mixed_infosets']} mixed spots, largest EV gap {ind['max_gap']:.1e}, "
        f"weighted mean {ind['mean_gap']:.1e}")
    out["final"] = {"iterations": 30000, "seconds": train, "exploitability": expl, "value": value, **ind}

    log("Sequence-form LP (independent check)")
    lp_rows = []
    for n in range(4, 14):
        g = Game(cards=n)
        t = time.perf_counter()
        v, info = seqform.solve_highs(g)
        tl = time.perf_counter() - t
        if n == 13:
            c_val, c_expl = value, expl
        else:
            c = Solver(g, "dcfr")
            c.iterate(3000)
            c_val, c_expl = c.value(), c.exploitability()
        row = {"cards": n, "lp": v, "cfr": c_val, "cfr_exploitability": c_expl, "sequences": info["sequences"][0],
               "lp_seconds": tl}
        if n <= 5:
            w, winfo = seqform.solve_own_ipm(g)
            row["own_ipm"] = w
            row["own_ipm_status"] = winfo["status"]
        lp_rows.append(row)
        extra = f"   own IPM {row['own_ipm']:.9f}" if "own_ipm" in row else ""
        log(f"  {n:2d} cards: LP {v:.9f}   CFR {c_val:.9f} (ε {c_expl:.1e})   {info['sequences'][0]} sequences{extra}")
    out["lp"] = lp_rows

    log("Bluffing against pot odds (second round, opening bets)")
    table = A.bluff_table(s, eq, rec)
    for r in table:
        log(f"  {r['history']:7s} seat {r['player']} pot {r['pot']:2d}: bets {r['bet_freq']:.0%}, bluffs "
            f"{r['bluff_share']:.3f} (pot odds {r['bluff_theory']:.3f}), a bluff is called {r['defend']:.3f} "
            f"(pot odds {r['defend_theory']:.3f})")
    out["bluffs"] = table

    log("Value of each card before the jack (chips per hand, from each seat)")
    v0, v1 = s.walk(s.root, s.ones(), s.ones(), eq)
    per_card = [(v0[0] * 13).tolist(), (v1[0] * 13).tolist()]
    log("  seat 0: " + " ".join(f"{x:+.2f}" for x in per_card[0]))
    log("  seat 1: " + " ".join(f"{x:+.2f}" for x in per_card[1]))
    out["card_values"] = per_card

    log("How much each habit costs (chips per hand, averaged over both seats)")
    styles = {}
    for kind in ("station", "maniac", "scared", "honest"):
        eq_gain, br_gain = [], []
        for seat in (0, 1):
            prof = A.style(s, eq, seat, kind)
            v = s.value(prof)
            eq_gain.append((value - v) if seat == 0 else (v - value))
            br, _ = s.best_response(1 - seat, prof)
            br_gain.append(br.sum() - (-value if seat == 0 else value))
        styles[kind] = {"equilibrium": float(np.mean(eq_gain)), "best_response": float(np.mean(br_gain))}
        log(f"  {kind:8s} the equilibrium AI wins {np.mean(eq_gain):.3f} more, a best response {np.mean(br_gain):.3f} more")
    out["styles"] = styles

    # how often the AI bluffs overall, as a player meets it
    log("How often the AI bets in round 2, and how many of those bets are bluffs (both seats, all spots)")
    tot_bet = tot_bluff = tot_spot = 0.0
    for node in A.opening_bets(s):
        r = rec[node.id]
        mine, opp = (r["r0"], r["r1"]) if node.player == 0 else (r["r1"], r["r0"])
        prob = mine * A.opponent_weight(s, node, opp, node.player)
        bet = eq[node.id][..., node.actions.index("b")]
        share = A.called_share(s, node, eq, rec)
        tot_spot += prob.sum()
        tot_bet += (prob * bet).sum()
        tot_bluff += (prob * bet * (share < 0.5)).sum()
    out["overall"] = {"bet": tot_bet / tot_spot, "bluff_of_bets": tot_bluff / tot_bet}
    log(f"  opens the betting {tot_bet / tot_spot:.1%} of the time; {tot_bluff / tot_bet:.1%} of those bets are bluffs")

    # export the strategy for the page
    H = by_history(s.root)
    arrays = {f"s:{n.history}": eq[n.id].astype(np.float32) for n in s.nodes if n.kind == "act"}
    np.savez_compressed(ROOT / "data/web/strategy.npz", **arrays)
    log(f"Saved {len(arrays)} strategy tables ({(ROOT / 'data/web/strategy.npz').stat().st_size / 1024:.0f} kB)")

    out["seconds"] = time.perf_counter() - t_all
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/metrics.json").write_text(json.dumps(out, indent=1))
    (ROOT / "data/web/metrics.json").write_text(json.dumps(out, separators=(",", ":")))
    (ROOT / "results/analyze.log").write_text("\n".join(LOG) + "\n")
    log(f"Done in {out['seconds']:.0f} s")
    assert H  # keep the import used


if __name__ == "__main__":
    main()
