"""Counterfactual regret minimization, run on whole ranges at once.

A player's information set is (their own card, the jack if it is showing, the betting so far). The betting is
public, so at every node of the betting tree one array row per card holds that player's strategy for every
information set at once. With the jack showing there is one more axis, one slice per possible jack. So every
array below has shape (B, N): B = 1 before the jack and B = 13 after it, N = 13 cards.

A walk down the tree carries each player's reach (how likely their own choices were to get here, per card)
and returns each player's counterfactual value per card: the chips they win, weighted by the chance of the deal
and by the opponent's reach. Card removal (the two secret cards and the jack are all different) is handled by
a validity mask at the terminals.

At a node where player p acts, with v_a the counterfactual value of action a and v the value of the current
mixed strategy, the instantaneous regret of a is v_a − v. Regret matching plays each action in proportion to
its positive accumulated regret. The average of the strategies played (weighted by the player's own reach)
converges to a Nash equilibrium, and the exploitability of that average measures how far it still is.

Variants:
    "cfr"    vanilla CFR: both players updated every iteration, uniform averaging (Zinkevich et al. 2007)
    "cfr+"   regret matching+, alternating updates, linear averaging (Tammelin 2014)
    "dcfr"   discounted CFR with α = 1.5, β = 0, γ = 2 (Brown and Sandholm 2019)
"""

from __future__ import annotations

import numpy as np

from .game import Game, Node, build, nodes


class Solver:
    def __init__(self, game: Game, variant: str = "cfr+"):
        self.game = game
        self.variant = variant
        self.root = build(game)
        self.nodes = nodes(self.root)
        self.N = game.cards
        self.M = game.marks
        self.V = game.valid()
        self.W = game.showdown()
        self.V1 = game.first_round_valid()
        self.regret: dict[int, np.ndarray] = {}
        self.total: dict[int, np.ndarray] = {}
        for n in self.nodes:
            if n.kind == "act":
                shape = (self.batch(n), self.N, len(n.actions))
                self.regret[n.id] = np.zeros(shape)
                self.total[n.id] = np.zeros(shape)
        # the jack can't be either player's card: mask[m, i] = 0 when i == m
        self.jack_mask = 1.0 - np.eye(self.N) if game.rounds == 2 else None
        self.iterations = 0

    def batch(self, node: Node) -> int:
        return self.M if node.round == 1 else 1

    # ---- strategies ----

    def current(self, node_id: int) -> np.ndarray:
        r = np.maximum(self.regret[node_id], 0)
        s = r.sum(axis=-1, keepdims=True)
        k = r.shape[-1]
        return np.where(s > 0, r / np.where(s > 0, s, 1), 1.0 / k)

    def average(self, node_id: int) -> np.ndarray:
        t = self.total[node_id]
        s = t.sum(axis=-1, keepdims=True)
        k = t.shape[-1]
        return np.where(s > 0, t / np.where(s > 0, s, 1), 1.0 / k)

    def average_profile(self) -> dict:
        return {i: self.average(i) for i in self.regret}

    def current_profile(self) -> dict:
        return {i: self.current(i) for i in self.regret}

    # ---- terminals ----

    def terminal(self, node: Node, r0: np.ndarray, r1: np.ndarray):
        g = self.game
        w = g.chance_weight(node.round)
        two_rounds = g.rounds == 2
        V = (self.V if node.round == 1 else self.V1) if two_rounds else self.V
        if node.kind == "fold":
            folder = node.player
            u0 = -node.put[0] if folder == 0 else node.put[1]
            v0 = w * u0 * np.einsum("bij,bj->bi", V, r1)
            v1 = -w * u0 * np.einsum("bij,bi->bj", V, r0)
            return v0, v1
        c = node.put[0]
        W = self.W
        v0 = w * c * np.einsum("bij,bj->bi", W, r1)
        v1 = -w * c * np.einsum("bij,bi->bj", W, r0)
        return v0, v1

    # ---- the walk ----

    def walk(self, node: Node, r0, r1, profile: dict, update: int | None = None, t: int = 0, record=None):
        """Counterfactual values (v0, v1) of every card at this node. `update` = player whose regrets and
        average strategy are updated on the way (None: just evaluate). `record`, if given, collects the reach
        and per-action values at each decision node."""
        if node.kind in ("fold", "showdown"):
            return self.terminal(node, r0, r1)
        if node.kind == "jack":
            m = self.jack_mask
            c0, c1 = self.walk(node.children[0], r0 * m, r1 * m, profile, update, t, record)
            return (c0 * m).sum(axis=0, keepdims=True), (c1 * m).sum(axis=0, keepdims=True)

        p = node.player
        s = profile[node.id]
        k = len(node.actions)
        vals0, vals1 = [], []
        for a in range(k):
            if p == 0:
                c0, c1 = self.walk(node.children[a], r0 * s[..., a], r1, profile, update, t, record)
            else:
                c0, c1 = self.walk(node.children[a], r0, r1 * s[..., a], profile, update, t, record)
            vals0.append(c0)
            vals1.append(c1)
        A0 = np.stack(vals0, axis=-1)
        A1 = np.stack(vals1, axis=-1)
        mine = A0 if p == 0 else A1
        v_mine = (mine * s).sum(axis=-1)
        if p == 0:
            v0, v1 = v_mine, A1.sum(axis=-1)
        else:
            v0, v1 = A0.sum(axis=-1), v_mine
        if record is not None:
            record[node.id] = {"r0": r0, "r1": r1, "action_values": mine, "value": v_mine}
        if update == p or update == "both":
            self._update(node, s, mine - v_mine[..., None], r0 if p == 0 else r1, t)
        return v0, v1

    def _update(self, node: Node, s, inst, own_reach, t):
        R = self.regret[node.id]
        if self.variant == "cfr+":
            np.maximum(R + inst, 0, out=R)
            self.total[node.id] += t * own_reach[..., None] * s
        elif self.variant == "dcfr":
            alpha, beta, gamma = 1.5, 0.0, 2.0
            pos = t**alpha / (t**alpha + 1)
            neg = t**beta / (t**beta + 1)
            R *= np.where(R > 0, pos, neg)
            R += inst
            self.total[node.id] *= (t / (t + 1)) ** gamma
            self.total[node.id] += own_reach[..., None] * s
        else:
            R += inst
            self.total[node.id] += own_reach[..., None] * s

    def ones(self):
        return np.ones((1, self.N))

    def iterate(self, n: int = 1):
        for _ in range(n):
            self.iterations += 1
            t = self.iterations
            if self.variant == "cfr":
                self.walk(self.root, self.ones(), self.ones(), self.current_profile(), "both", t)
            else:
                for p in (0, 1):
                    self.walk(self.root, self.ones(), self.ones(), self.current_profile(), p, t)

    # ---- evaluation ----

    def value(self, profile: dict | None = None) -> float:
        """Player 0's expected chips per hand when both play `profile` (default: the average strategy)."""
        profile = self.average_profile() if profile is None else profile
        v0, _ = self.walk(self.root, self.ones(), self.ones(), profile)
        return float(v0.sum())

    def best_response(self, player: int, profile: dict | None = None):
        """Value per card of the best response for `player` to the other player's strategy in `profile`, and
        the best-response strategy itself (pure, one action per information set)."""
        profile = self.average_profile() if profile is None else profile
        br: dict[int, np.ndarray] = {}

        def go(node: Node, opp_reach):
            if node.kind in ("fold", "showdown"):
                r = (self.ones() if node.round == 0 else np.ones((self.M, self.N)))
                pair = (r, opp_reach) if player == 0 else (opp_reach, r)
                return self.terminal(node, *pair)[player]
            if node.kind == "jack":
                m = self.jack_mask
                return (go(node.children[0], opp_reach * m) * m).sum(axis=0, keepdims=True)
            k = len(node.actions)
            if node.player == player:
                vals = np.stack([go(node.children[a], opp_reach) for a in range(k)], axis=-1)
                best = vals.argmax(axis=-1)
                br[node.id] = np.eye(k)[best]
                return vals.max(axis=-1)
            s = profile[node.id]
            return sum(go(node.children[a], opp_reach * s[..., a]) for a in range(k))

        v = go(self.root, self.ones())
        return v, br

    def exploitability(self, profile: dict | None = None) -> float:
        """How much, on average over the two seats, a perfect opponent who knew the strategy would win against
        it, in chips per hand. Zero exactly at a Nash equilibrium."""
        profile = self.average_profile() if profile is None else profile
        b0, _ = self.best_response(0, profile)
        b1, _ = self.best_response(1, profile)
        return float((b0.sum() + b1.sum()) / 2)
