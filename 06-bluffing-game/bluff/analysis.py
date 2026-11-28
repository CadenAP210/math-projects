"""Reading an equilibrium: what each hand expects from each action, how often the bets are bluffs, and how a
player's own habits could be punished.

Expected values. The walk's counterfactual values are weighted by the chance of the deal and by the opponent's
reach. Dividing by the total weight of the opponent's possible cards turns them into plain conditional
expectations: "holding this card, with this history, betting here is worth +1.3 chips from now to the end of
the hand (counting what's already in the pot), if both players keep playing the equilibrium".

Bluffs. A bet is called a bluff here when the hand would lose more often than it wins against the hands that
call or raise it. Classic pot-odds reasoning says that in a bet of b into a pot p, an unexploitable bettor's
range is a share b / (p + 2b) of bluffs (the caller then gets exactly the price they are paying, so calling and
folding pay the same), and a bluff gets called a share p / (p + b) of the time (so it gains nothing).
Those formulas are derived for a toy game where every hand is either the nuts or air. This game has neither,
so the measured shares show how far that intuition carries.
"""

from __future__ import annotations

import numpy as np

from .cfr import Solver
from .game import Node


def record(solver: Solver, profile: dict) -> dict:
    rec: dict = {}
    solver.walk(solver.root, solver.ones(), solver.ones(), profile, record=rec)
    return rec


def opponent_weight(solver: Solver, node: Node, opp_reach: np.ndarray, player: int) -> np.ndarray:
    """Σ_j P(deal) · reach_opp(j) over the opponent cards j compatible with each of `player`'s cards."""
    g = solver.game
    if g.rounds == 2 and node.round == 0:
        V, w = solver.V1, g.chance_weight(0)
    else:
        V, w = solver.V, g.chance_weight(node.round)
    if player == 0:
        return w * np.einsum("bij,bj->bi", V, opp_reach)
    return w * np.einsum("bij,bi->bj", V, opp_reach)


def action_ev(solver: Solver, rec: dict, node: Node) -> np.ndarray:
    """EV[b, card, action] in chips: the actor's expected net result for the whole hand, given its card, the
    jack (slice b) and the history, if it takes the action and both sides then play `rec`'s profile.
    NaN where the information set can't be reached by the opponent's play."""
    r = rec[node.id]
    p = node.player
    opp = r["r1"] if p == 0 else r["r0"]
    norm = opponent_weight(solver, node, opp, p)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(norm[..., None] > 1e-15, r["action_values"] / norm[..., None], np.nan)


def opponent_cards(solver: Solver, rec: dict, node: Node, b: int, card: int) -> np.ndarray:
    """What the actor should believe about the opponent's card: P(opponent holds j | own card, history)."""
    r = rec[node.id]
    p = node.player
    opp = (r["r1"] if p == 0 else r["r0"])[b].copy()
    opp[card] = 0
    if solver.game.rounds == 2 and node.round == 1:
        opp[b] = 0
    s = opp.sum()
    return opp / s if s > 0 else opp


def opening_bets(solver: Solver):
    """Second-round spots where a player can open the betting."""
    return [n for n in solver.nodes if n.kind == "act" and n.round == 1 and "b" in n.actions and "c" not in n.actions]


def called_share(solver: Solver, node: Node, profile: dict, rec: dict) -> np.ndarray:
    """share[jack, card]: how often a bet from this spot wins at showdown (ties count half) against the hands
    that call or raise it. Below one half, the bet is a bluff."""
    child = node.children[node.actions.index("b")]
    r = rec[node.id]
    opp = r["r1"] if node.player == 0 else r["r0"]
    cont_w = opp * (profile[child.id][..., 1] + profile[child.id][..., 2])
    W, V = solver.W, solver.V
    Wp = W if node.player == 0 else -W.transpose(0, 2, 1)
    Vp = V if node.player == 0 else V.transpose(0, 2, 1)
    wins = np.einsum("bij,bj->bi", (Wp > 0) * Vp, cont_w) + 0.5 * np.einsum("bij,bj->bi", (Wp == 0) * Vp, cont_w)
    total = np.einsum("bij,bj->bi", Vp, cont_w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, wins / total, 0.0)


def bluff_table(solver: Solver, profile: dict, rec: dict) -> list:
    """For every second-round spot where a player can open the betting: the measured share of bluffs among the
    bets, the measured share of the opponent's hands that continue, and the two pot-odds predictions."""
    g = solver.game
    rows = []
    valid = solver.V
    for node in opening_bets(solver):
        a_bet = node.actions.index("b")
        child = node.children[a_bet]
        p = node.player
        r = rec[node.id]
        mine, opp = (r["r0"], r["r1"]) if p == 0 else (r["r1"], r["r0"])
        bet_w = mine * profile[node.id][..., a_bet]  # (M, N): own reach × chance to bet
        cont = profile[child.id][..., 1] + profile[child.id][..., 2]  # call or raise
        Vp = valid if p == 0 else valid.transpose(0, 2, 1)
        share = called_share(solver, node, profile, rec)
        joint = bet_w * np.einsum("bij,bj->bi", Vp, opp)  # P(this deal, reach here, bet), up to a constant
        if joint.sum() <= 0:
            continue
        bluff = float((joint * (share < 0.5)).sum() / joint.sum())
        # defence as a bluff sees it: P(the opponent continues | my card), averaged over the bluffs. (Averaged
        # over every bet it comes out lower, because value bets block different cards; the pot-odds argument is
        # about what makes a bluff break even.)
        seen = np.einsum("bij,bj->bi", Vp, opp)
        with np.errstate(invalid="ignore", divide="ignore"):
            p_cont = np.where(seen > 0, np.einsum("bij,bj->bi", Vp, opp * cont) / seen, 0.0)
        bw = joint * (share < 0.5)
        defend = float((bw * p_cont).sum() / bw.sum()) if bw.sum() > 0 else float("nan")
        pot = sum(node.put)
        bet = g.bets[node.round]
        rows.append({
            "history": node.history,
            "player": p,
            "pot": pot,
            "bet": bet,
            "bet_freq": float(joint.sum() / (mine * np.einsum("bij,bj->bi", Vp, opp)).sum()),
            "bluff_share": bluff,
            "bluff_theory": bet / (pot + 2 * bet),
            "defend": defend,
            "defend_theory": pot / (pot + bet),
        })
    return rows


class Model:
    """A running estimate of one seat's strategy from the decisions seen so far. Each information set starts
    with `prior` pretend observations of the equilibrium, so a few hands can't produce a wild model, and the
    real counts take over as they pile up."""

    def __init__(self, solver: Solver, equilibrium: dict, prior: float = 3.0):
        self.solver = solver
        self.eq = equilibrium
        self.prior = prior
        self.counts = {k: np.zeros_like(v) for k, v in equilibrium.items()}
        self.seen = 0

    def observe(self, node_id: int, b: int, card: int, action: int):
        self.counts[node_id][b, card, action] += 1
        self.seen += 1

    def profile(self, seat: int) -> dict:
        out = dict(self.eq)
        for n in self.solver.nodes:
            if n.kind == "act" and n.player == seat:
                c = self.counts[n.id]
                k = c.sum(axis=-1, keepdims=True)
                out[n.id] = (c + self.prior * self.eq[n.id]) / (k + self.prior)
        return out

    def report(self, seat: int) -> dict:
        """How much a perfect opponent could win from the modelled seat, against how much the equilibrium
        wins from it. `seat` is the modelled player."""
        s = self.solver
        prof = self.profile(seat)
        other = 1 - seat
        br, br_strategy = s.best_response(other, prof)
        v0 = s.value(prof)  # the equilibrium AI against the model, player 0's view
        eq_against = v0 if other == 0 else -v0
        game_value = s.value(self.eq)
        eq_seat = game_value if other == 0 else -game_value
        return {
            "best_response": float(br.sum()),  # what an exploiter in the other seat would make per hand
            "equilibrium": float(eq_against),  # what the equilibrium AI makes from the model per hand
            "fair": float(eq_seat),  # what the other seat makes against a perfect player
            "strategy": br_strategy,
        }


def indifference(solver: Solver, profile: dict, rec: dict, mix: float = 0.05, reach: float = 1e-4) -> dict:
    """The exact property behind every bluff: at an equilibrium, a hand that mixes between actions must
    expect the same from each action it uses, or it would drop the worse one. Over every information set that
    comes up in at least a fraction `reach` of all hands (spots the opponent almost never creates carry almost
    no weight in the equilibrium conditions, so their EVs can be anything) and where the player uses at least
    two actions at least `mix` of the time: the largest gap between those actions' EVs, and the average gap
    weighted by how often the spot comes up."""
    worst = weighted = mass = 0.0
    count = 0
    for node in solver.nodes:
        if node.kind != "act":
            continue
        r = rec[node.id]
        own, opp = (r["r0"], r["r1"]) if node.player == 0 else (r["r1"], r["r0"])
        prob = own * opponent_weight(solver, node, opp, node.player)  # P(this information set) per hand
        ev = action_ev(solver, rec, node)
        s = profile[node.id]
        used = s > mix
        ok = (used.sum(axis=-1) >= 2) & (prob > reach) & np.isfinite(ev).all(axis=-1)
        if not ok.any():
            continue
        hi = np.where(used, ev, -np.inf).max(axis=-1)
        lo = np.where(used, ev, np.inf).min(axis=-1)
        gap = (hi - lo)[ok]
        count += int(ok.sum())
        worst = max(worst, float(gap.max()))
        weighted += float((gap * prob[ok]).sum())
        mass += float(prob[ok].sum())
    return {"mixed_infosets": count, "max_gap": worst, "mean_gap": weighted / mass if mass else 0.0}


def style(solver: Solver, equilibrium: dict, seat: int, kind: str) -> dict:
    """Some recognisable human habits, as strategies for one seat (the other seat keeps the equilibrium).
        station   never folds and never bets: checks, or calls
        maniac    bets or raises whenever allowed, otherwise calls
        honest    the equilibrium, except it never bluffs in the second round (those bets become checks)
        scared    the equilibrium, except it folds to every raise"""
    prof = dict(equilibrium)
    rec = record(solver, equilibrium) if kind == "honest" else None
    for n in solver.nodes:
        if n.kind != "act" or n.player != seat:
            continue
        s = equilibrium[n.id].copy()
        k = len(n.actions)
        if kind == "station":
            s = np.zeros_like(s)
            s[..., n.actions.index("c" if "c" in n.actions else "k")] = 1
        elif kind == "maniac":
            s = np.zeros_like(s)
            s[..., n.actions.index("b" if "b" in n.actions else "c")] = 1
        elif kind == "honest" and n in opening_bets(solver):
            bluff = called_share(solver, n, equilibrium, rec) < 0.5
            ib, ik = n.actions.index("b"), n.actions.index("k")
            moved = np.where(bluff, s[..., ib], 0)
            s[..., ib] -= moved
            s[..., ik] += moved
        elif kind == "scared" and "f" in n.actions and n.history.split("/")[-1].count("b") >= 2:
            s = np.zeros_like(s)
            s[..., n.actions.index("f")] = 1
        prof[n.id] = s
        assert s.shape[-1] == k
    return prof
