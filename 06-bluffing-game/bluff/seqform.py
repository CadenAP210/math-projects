"""The same game as a linear program (the sequence form of Koller, Megiddo and von Stengel, 1996), as an
independent check on CFR.

A sequence is a player's own action history: (information set, action). A strategy in sequence form gives
each sequence the probability that the player's own choices produce it. These "realization weights" x and y
satisfy linear constraints, E x = e and F y = f: the empty sequence has weight 1, and the weights of the actions
at an information set add up to the weight of the sequence that led there. Player 0's expected payoff is
xᵀ A y, where A[s, t] adds up chance × payoff over the deals and terminals where s and t are the two players'
last sequences.

The equilibrium solves   max_x min_y xᵀAy.   For fixed x the inner minimum is an LP whose dual is
max_q fᵀq subject to Fᵀq ≤ Aᵀx, so the whole problem is one LP:

    maximize fᵀq   over x ≥ 0 and free q,   subject to   E x = e,   Fᵀq − Aᵀx ≤ 0.

Its optimum is the game value for player 0.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .game import Game, build, nodes


def sequence_form(game: Game):
    root = build(game)
    N, M = game.cards, game.marks
    index = [{(): 0}, {(): 0}]  # sequence → column, per player; () is the empty sequence
    parent_of = [{}, {}]  # information set (node, b, card) → parent sequence

    def seq(p, key):
        d = index[p]
        if key not in d:
            d[key] = len(d)
        return d[key]

    def impossible(node, b, i):
        """After the jack, holding the jack's own card can't happen. Leaving those information sets in adds
        columns with no payoff at all, which makes the LP degenerate enough to stall an interior-point method."""
        return game.rounds == 2 and node.round == 1 and b == i

    entries = []  # (s0, s1, value)
    V = game.valid()

    def go(node, last0, last1):
        """last_p(b, i) gives player p's last sequence for jack slice b and card i."""
        if node.kind == "jack":
            go(node.children[0], last0, last1)
            return
        if node.kind in ("fold", "showdown"):
            w = game.chance_weight(node.round)
            if node.kind == "fold":
                u0 = -node.put[0] if node.player == 0 else node.put[1]
            else:
                u0 = node.put[0]
            two = game.rounds == 2
            slices = range(M) if (node.round == 1 or not two) else [None]
            W = game.showdown()
            for b in slices:
                bb = 0 if b is None else b
                for i in range(N):
                    for j in range(N):
                        if node.kind == "showdown":
                            sign = W[bb, i, j]
                            if sign == 0:
                                continue
                            val = w * u0 * sign
                            entries.append((seq(0, last0(bb, i)), seq(1, last1(bb, j)), val))
                        else:
                            if b is None:
                                if i == j:
                                    continue
                                # summed over the jack later never happens: a round-1 fold has no jack
                                val = w * u0
                            else:
                                if not V[b, i, j]:
                                    continue
                                val = w * u0
                            entries.append((seq(0, last0(bb, i)), seq(1, last1(bb, j)), val))
            return
        p = node.player
        batch = M if node.round == 1 else 1
        last = last0 if p == 0 else last1
        for b in range(batch):
            for i in range(N):
                if not impossible(node, b, i):
                    parent_of[p][(node.id, b, i)] = last(b, i)
        for a, child in enumerate(node.children):
            def mine(b, i, a=a, nid=node.id, rd=node.round):
                return (nid, b if rd == 1 else 0, i, a)
            if p == 0:
                go(child, mine, last1)
            else:
                go(child, last0, mine)

    go(root, lambda b, i: (), lambda b, i: ())
    # register every action sequence so constraint rows exist even when a sequence never hits a payoff
    for n in nodes(root):
        if n.kind != "act":
            continue
        batch = M if n.round == 1 else 1
        for b in range(batch):
            for i in range(N):
                if impossible(n, b, i):
                    continue
                for a in range(len(n.actions)):
                    seq(n.player, (n.id, b, i, a))

    n0, n1 = len(index[0]), len(index[1])
    s0, s1, v = zip(*entries)
    A = sp.coo_matrix((v, (s0, s1)), shape=(n0, n1)).tocsr()

    def constraints(p, n):
        rows, cols, vals = [0], [0], [1.0]
        infosets = sorted(parent_of[p])
        for r, (nid, b, i) in enumerate(infosets, start=1):
            k = len(next(x for x in nodes(root) if x.id == nid).actions)
            for a in range(k):
                rows.append(r)
                cols.append(index[p][(nid, b, i, a)])
                vals.append(1.0)
            rows.append(r)
            cols.append(index[p][parent_of[p][(nid, b, i)]])
            vals.append(-1.0)
        E = sp.coo_matrix((vals, (rows, cols)), shape=(len(infosets) + 1, n)).tocsr()
        e = np.zeros(len(infosets) + 1)
        e[0] = 1
        return E, e

    E, e = constraints(0, n0)
    F, f = constraints(1, n1)
    return A, E, e, F, f, index


def solve_highs(game: Game):
    """The LP solved by HiGHS through SciPy. Returns the game value for player 0 and the problem size."""
    from scipy.optimize import linprog

    A, E, e, F, f, _ = sequence_form(game)
    nx, nq = A.shape[0], F.shape[0]
    # variables [x (nx), q (nq)]; minimize −fᵀq
    c = np.concatenate([np.zeros(nx), -f])
    A_ub = sp.hstack([-A.T, F.T]).tocsr()
    b_ub = np.zeros(A.shape[1])
    A_eq = sp.hstack([E, sp.csr_matrix((E.shape[0], nq))]).tocsr()
    bounds = [(0, None)] * nx + [(None, None)] * nq
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=e, bounds=bounds, method="highs")
    return -r.fun, {"sequences": (nx, A.shape[1]), "nonzeros": A.nnz, "status": r.status}


def solve_own_ipm(game: Game):
    """The same LP solved by project 15's interior-point method (dense, so only for small decks). The IPM
    wants  min cᵀz,  Gz = h,  z ≥ 0. Splitting the free q into q⁺ − q⁻ leaves a direction the IPM can drift
    along forever (it stalled), so q is shifted instead: q = q′ − K with K larger than any |q| can be (a
    counterfactual value never exceeds the chips one player can lose in a hand), and each inequality gets a slack."""
    from lp.ipm import solve

    A, E, e, F, f, _ = sequence_form(game)
    K = 1.0 + game.ante + game.max_bets * sum(game.bets)  # more than anyone can lose in one hand
    A, E, F = A.toarray(), E.toarray(), F.toarray()
    nx, ny, nq = A.shape[0], A.shape[1], F.shape[0]
    # z = [x, q′, slack];   Fᵀq′ − Aᵀx + slack = K Fᵀ1
    G = np.zeros((E.shape[0] + ny, nx + nq + ny))
    G[: E.shape[0], :nx] = E
    G[E.shape[0]:, :nx] = -A.T
    G[E.shape[0]:, nx:nx + nq] = F.T
    G[E.shape[0]:, nx + nq:] = np.eye(ny)
    h = np.concatenate([e, K * F.T @ np.ones(nq)])
    c = np.concatenate([np.zeros(nx), -f, np.zeros(ny)])
    r = solve(G, h, c)
    value = -r.objective - K * float(f.sum())
    return value, {"status": r.status, "iterations": r.iterations, "size": G.shape}
