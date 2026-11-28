"""What the page calls. The game itself runs here: dealing, the AI's choices, the explanation after each hand,
the record of the player's decisions, and live training runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bluff import analysis as A
from bluff.cfr import Solver
from bluff.game import JACK, by_history

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"k": "check", "b": "bet", "c": "call", "f": "fold"}

_S: dict = {}


def _setup():
    if _S:
        return _S
    solver = Solver(JACK, "dcfr")
    z = np.load(ROOT / "data/web/strategy.npz")
    eq = {}
    for n in solver.nodes:
        if n.kind == "act":
            eq[n.id] = z[f"s:{n.history}"].astype(float)
    rec = A.record(solver, eq)
    ev = {n.id: A.action_ev(solver, rec, n) for n in solver.nodes if n.kind == "act"}
    share = {n.id: A.called_share(solver, n, eq, rec) for n in A.opening_bets(solver)}
    _S.update(solver=solver, eq=eq, rec=rec, ev=ev, share=share, H=by_history(solver.root),
              model=A.Model(solver, eq), rng=np.random.default_rng(), hand=None, stats=_fresh_stats(),
              trainers={})
    return _S


def _fresh_stats():
    return {"hands": 0, "net": 0.0, "mistake_cost": 0.0, "decisions": 0, "leaks": {}, "by_seat": [0.0, 0.0],
            "hands_by_seat": [0, 0], "ai_bluffs": 0, "ai_bets": 0}


def metrics():
    return json.loads((ROOT / "data/web/metrics.json").read_text())


def warm():
    S = _setup()
    return {"value": S["solver"].value(S["eq"])}


# ---- a hand ----

def _name(a, history):
    seg = history.split("/")[-1]
    if a == "b" and "b" in seg:
        return "raise"
    return NAMES[a]


def _node(history):
    return _S["H"][history]


def _slice(node, hand):
    return hand["jack"] if node.round == 1 else 0


def new_hand(human_seat: int):
    S = _setup()
    rng = S["rng"]
    cards = rng.choice(13, size=3, replace=False)
    S["hand"] = {"seat": int(human_seat), "cards": [int(cards[0]), int(cards[1])], "jack": int(cards[2]),
                 "history": "", "events": [], "done": False, "result": None}
    return _advance()


def act(action: str):
    S = _S
    hand = S["hand"]
    node = _node(hand["history"])
    assert node.kind == "act" and node.player == hand["seat"] and action in node.actions
    me = hand["seat"]
    card = hand["cards"][me]
    b = _slice(node, hand)
    a = node.actions.index(action)
    ev = S["ev"][node.id][b, card]
    eq = S["eq"][node.id][b, card]
    best = float(np.nanmax(ev))
    cost = float(best - ev[a]) if np.isfinite(ev[a]) else 0.0
    S["model"].observe(node.id, b, card, a)
    st = S["stats"]
    st["decisions"] += 1
    st["mistake_cost"] += cost
    if cost > 0.05:
        key = f"{node.history}|{b}|{card}"
        L = st["leaks"].setdefault(key, {"history": node.history, "jack": b if node.round == 1 else None,
                                          "card": card, "round": node.round, "chose": _name(action, node.history),
                                          "best": _name(node.actions[int(np.nanargmax(ev))], node.history),
                                          "cost": 0.0, "times": 0})
        L["cost"] += cost
        L["times"] += 1
    hand["events"].append({"who": "you", "action": _name(action, node.history), "code": action, "history": node.history,
                           "ev": _clean(ev), "eq": eq.tolist(), "actions": [_name(x, node.history) for x in node.actions],
                           "cost": cost})
    hand["history"] += action
    return _advance()


def _clean(x):
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(x).ravel()]


def _advance():
    """Let the AI act until it is the player's turn or the hand is over."""
    S = _S
    hand = S["hand"]
    while True:
        node = _node(hand["history"])
        if node.kind == "jack":
            hand["history"] += "/"
            hand["events"].append({"who": "jack", "jack": hand["jack"]})
            continue
        if node.kind in ("fold", "showdown"):
            return _finish(node)
        if node.player == hand["seat"]:
            return _state()
        ai = 1 - hand["seat"]
        card = hand["cards"][ai]
        b = _slice(node, hand)
        probs = S["eq"][node.id][b, card]
        probs = probs / probs.sum()
        a = int(S["rng"].choice(len(probs), p=probs))
        action = node.actions[a]
        ev = S["ev"][node.id][b, card]
        ev_e = {"who": "ai", "action": _name(action, node.history), "code": action, "history": node.history,
                "probs": probs.tolist(), "actions": [_name(x, node.history) for x in node.actions], "ev": _clean(ev),
                "round": node.round}
        if node.id in S["share"] and action == "b":
            sh = float(S["share"][node.id][b, card])
            ev_e["called_share"] = sh
            ev_e["bluff"] = sh < 0.5
            S["stats"]["ai_bets"] += 1
            S["stats"]["ai_bluffs"] += int(sh < 0.5)
        # what the AI believes about the player's card
        ev_e["belief"] = A.opponent_cards(S["solver"], S["rec"], node, b, card).tolist()
        hand["events"].append(ev_e)
        hand["history"] += action


def _finish(node):
    S = _S
    hand = S["hand"]
    me = hand["seat"]
    i, j = hand["cards"]
    if node.kind == "fold":
        u0 = -node.put[0] if node.player == 0 else node.put[1]
    else:
        m = hand["jack"]
        u0 = node.put[0] * int(np.sign(abs(j - m) - abs(i - m)))
    mine = u0 if me == 0 else -u0
    hand["done"] = True
    hand["result"] = mine
    hand["end"] = node.kind
    hand["folder"] = node.player if node.kind == "fold" else None
    st = S["stats"]
    st["hands"] += 1
    st["net"] += mine
    st["by_seat"][me] += mine
    st["hands_by_seat"][me] += 1
    return _state()


def _state():
    S = _S
    hand = S["hand"]
    node = _node(hand["history"])
    me = hand["seat"]
    shown_jack = "/" in hand["history"]
    out = {
        "seat": me,
        "card": hand["cards"][me],
        "jack": hand["jack"] if shown_jack else None,
        "history": hand["history"],
        "put": list(node.put),
        "events": hand["events"],
        "done": hand["done"],
        "stats": _stats(),
    }
    if hand["done"]:
        out.update(result=hand["result"], ai_card=hand["cards"][1 - me], jack=hand["jack"] if shown_jack else None,
                   unseen_jack=None if shown_jack else hand["jack"], end=hand["end"], folder=hand["folder"])
    else:
        out["actions"] = [{"code": a, "name": _name(a, node.history)} for a in node.actions]
        bet = JACK.bets[node.round]
        out["to_call"] = node.put[1 - me] - node.put[me]
        out["bet_size"] = bet
    return out


def _stats():
    st = _S["stats"]
    leaks = sorted(st["leaks"].values(), key=lambda L: -L["cost"])[:5]
    return {k: v for k, v in st.items() if k != "leaks"} | {"leaks": leaks, "observed": _S["model"].seen}


def reset_stats():
    S = _setup()
    S["stats"] = _fresh_stats()
    S["model"] = A.Model(S["solver"], S["eq"])
    return _stats()


def style_report():
    """How a perfect opponent would fare against the player's habits so far, from each seat."""
    S = _setup()
    out = []
    for seat in (0, 1):
        r = S["model"].report(seat)
        out.append({"seat": seat, "best_response": r["best_response"], "equilibrium": r["equilibrium"],
                    "fair": r["fair"]})
    return {"seats": out, "observed": S["model"].seen}


# ---- strategy explorer ----

def spots():
    S = _setup()
    return [{"history": n.history, "player": n.player, "round": n.round, "actions": list(n.actions),
             "names": [_name(a, n.history) for a in n.actions], "put": list(n.put)}
            for n in S["solver"].nodes if n.kind == "act"]


def spot(history: str, jack: int):
    S = _setup()
    n = _node(history)
    b = jack if n.round == 1 else 0
    r = S["rec"][n.id]
    own = (r["r0"] if n.player == 0 else r["r1"])[b]
    opp = (r["r1"] if n.player == 0 else r["r0"])[b]
    out = {"history": history, "player": n.player, "round": n.round, "names": [_name(a, n.history) for a in n.actions],
           "strategy": S["eq"][n.id][b].tolist(), "ev": [_clean(e) for e in S["ev"][n.id][b]],
           "reach": own.tolist(), "opp_reach": opp.tolist(), "pot": sum(n.put), "put": list(n.put)}
    if n.id in S["share"]:
        out["called_share"] = S["share"][n.id][b].tolist()
    return out


# ---- live training ----

def train(variant: str, iterations: int, restart: bool = False):
    S = _setup()
    tr = S["trainers"]
    if restart or variant not in tr:
        tr[variant] = Solver(JACK, variant)
    s = tr[variant]
    s.iterate(int(iterations))
    return {"variant": variant, "iterations": s.iterations, "exploitability": s.exploitability()}


def dispatch(fn: str, args: str):
    kw = json.loads(args) if args else {}
    return json.dumps(globals()[fn](**kw), allow_nan=False)
