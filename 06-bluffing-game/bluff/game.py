"""The rules, written so the same code can also describe Kuhn poker (used as a known-answer test).

The game on the page ("closest to the jack"):

    13 cards numbered 1 to 13, one of each. Both players ante 1 and get one secret card.
    Round 1: player 0 acts first. Check or bet 2; facing a bet, fold, call, or raise once more.
    The jack: a third card is turned face up.
    Round 2: the same, with bets of 4.
    Showdown: the card closer to the jack wins the pot; equally close cards split it.

A one-round game with rule "high" is Kuhn poker when the deck has 3 cards, the ante is 1, the bet is 1 and
only one bet is allowed per round.

The betting tree is the same for every deal, so it is built once. Each node records who acts, the chips each
player has put in, and the history string: k = check, b = bet or raise, c = call, f = fold, and "/" between
rounds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Game:
    cards: int = 13
    ante: int = 1
    bets: tuple = (2, 4)  # bet size in each round; two rounds means a jack is turned between them
    max_bets: int = 2  # bets per round, counting the first bet and the raises
    rule: str = "closest"  # "closest" to the jack, or "high" card wins (one-round games only)

    @property
    def rounds(self) -> int:
        return len(self.bets)

    @property
    def marks(self) -> int:
        """How many different jacks can appear (1 when there is no public card)."""
        return self.cards if self.rounds == 2 else 1

    def chance_weight(self, round_: int) -> float:
        """Probability of one particular deal reaching a terminal in this round: both secret cards, and the
        jack if it has been turned."""
        n = self.cards
        w = 1.0 / (n * (n - 1))
        if round_ == 1:
            w /= n - 2
        return w

    def valid(self) -> np.ndarray:
        """V[m, i, j] = 1 when player 0 holding i, player 1 holding j and jack m can all happen together."""
        n, M = self.cards, self.marks
        i = np.arange(n)[None, :, None]
        j = np.arange(n)[None, None, :]
        m = np.arange(M)[:, None, None]
        v = i != j
        if self.rounds == 2:
            v = v & (i != m) & (j != m)
        return v.astype(float)

    def showdown(self) -> np.ndarray:
        """W[m, i, j] = +1 if player 0's card i beats j with jack m, −1 if it loses, 0 for a split or an
        impossible deal."""
        n, M = self.cards, self.marks
        i = np.arange(n)[None, :, None]
        j = np.arange(n)[None, None, :]
        m = np.arange(M)[:, None, None]
        if self.rule == "high":
            w = np.sign(i - j) + 0 * m
        else:
            w = np.sign(np.abs(j - m) - np.abs(i - m))
        return w * self.valid()

    def first_round_valid(self) -> np.ndarray:
        n = self.cards
        return (1.0 - np.eye(n))[None]


KUHN = Game(cards=3, ante=1, bets=(1,), max_bets=1, rule="high")
JACK = Game()


@dataclass
class Node:
    kind: str  # "act", "fold", "showdown", "jack"
    history: str
    round: int
    put: tuple  # chips each player has in the pot
    player: int = -1  # who acts, or who folded
    actions: tuple = ()
    children: list = field(default_factory=list)
    id: int = -1


def build(game: Game) -> Node:
    """The public betting tree. Every node is reached by the same history whatever the cards are."""
    nodes: list[Node] = []

    def add(node: Node) -> Node:
        node.id = len(nodes)
        nodes.append(node)
        return node

    def betting(history, round_, put, player, bets, facing):
        actions = ("f", "c") if facing else ("k",)
        if bets < game.max_bets:
            actions = actions + ("b",)
        node = add(Node("act", history, round_, put, player, actions))
        for a in actions:
            h = history + a
            p = list(put)
            if a == "f":
                node.children.append(add(Node("fold", h, round_, put, player)))
                continue
            if a == "c":
                p[player] = p[1 - player]
                node.children.append(end_round(h, round_, tuple(p)))
                continue
            if a == "b":
                p[player] = p[1 - player] + game.bets[round_]
                node.children.append(betting(h, round_, tuple(p), 1 - player, bets + 1, True))
                continue
            # check: the round ends when the second player checks behind
            if player == 1:
                node.children.append(end_round(h, round_, put))
            else:
                node.children.append(betting(h, round_, put, 1, bets, False))
        return node

    def end_round(history, round_, put):
        if round_ + 1 < game.rounds:
            jack = add(Node("jack", history, round_, put))
            jack.children.append(betting(history + "/", round_ + 1, put, 0, 0, False))
            return jack
        return add(Node("showdown", history, round_, put))

    root = betting("", 0, (game.ante, game.ante), 0, 0, False)
    root.all = nodes  # type: ignore[attr-defined]
    return root


def nodes(root: Node) -> list[Node]:
    return root.all  # type: ignore[attr-defined]


def by_history(root: Node) -> dict:
    return {n.history: n for n in nodes(root)}
