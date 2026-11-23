"""Finite Markov decision processes as arrays, and the environments built from them.

An MDP here is P[s, a, s'] (transition probabilities) and R[s, a, s'] (the reward for that transition).
A terminal state has no outgoing probability at all: its row of P is zero, so every Bellman backup gives it
value exactly 0. That is the "terminal states have zero future value" rule, built into the data instead of
remembered at each call site.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Actions in grid order: up, right, down, left.
MOVES = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)])
ARROWS = "↑→↓←"


@dataclass
class MDP:
    P: np.ndarray                      # (S, A, S)
    R: np.ndarray                      # (S, A, S)
    gamma: float
    start: np.ndarray                  # (S,) start distribution
    terminal: np.ndarray               # (S,) bool
    shape: tuple[int, int] | None = None
    cells: np.ndarray | None = None    # (S,) grid index of each state, for drawing
    info: dict = field(default_factory=dict)

    @property
    def n_states(self) -> int:
        return self.P.shape[0]

    @property
    def n_actions(self) -> int:
        return self.P.shape[1]

    @property
    def expected_reward(self) -> np.ndarray:
        """r(s, a) = Σ_s' P(s'|s,a) R(s,a,s')."""
        return np.einsum("sat,sat->sa", self.P, self.R)

    def check(self) -> None:
        rows = self.P.sum(axis=2)
        live = ~self.terminal
        assert np.allclose(rows[live], 1.0), "non-terminal rows must sum to 1"
        assert np.allclose(rows[self.terminal], 0.0), "terminal rows must be empty"
        assert np.all(self.P >= 0)


def gridworld(layout: list[str] | str, gamma: float = 0.95, slip: float = 0.0, step: float = 0.0,
              rewards: dict[str, float] | None = None, episodic: bool = False) -> MDP:
    """A grid from a character map.

    ``#`` wall, ``S`` start, ``.`` floor, and every character in ``rewards`` is an exit (by default ``G``
    pays +1 and the pit ``X`` pays −1). With probability ``slip`` the move goes to one of the two
    perpendicular directions instead (half each). Bumping into a wall or the edge leaves you in place,
    and every move pays ``step``. Entering an exit pays its reward; in the default *continuing* version you
    are then carried back to S, so the process never ends, and with ``episodic=True`` exits are terminal.
    """
    if isinstance(layout, str):
        layout = [row for row in layout.strip().splitlines()]
    rewards = {"G": 1.0, "X": -1.0} if rewards is None else dict(rewards)
    exits = set(rewards)
    H, W = len(layout), len(layout[0])
    grid = np.array([list(row) for row in layout])
    open_cells = [(r, c) for r in range(H) for c in range(W) if grid[r, c] != "#"]
    index = {rc: i for i, rc in enumerate(open_cells)}
    S, A = len(open_cells), 4
    starts = [index[rc] for rc in open_cells if grid[rc] == "S"]
    if not starts:
        raise ValueError("layout needs an S")
    start = np.zeros(S)
    start[starts] = 1.0 / len(starts)

    P = np.zeros((S, A, S))
    R = np.zeros((S, A, S))
    terminal = np.zeros(S, bool)
    for (r, c), s in index.items():
        kind = grid[r, c]
        if episodic and kind in exits:
            terminal[s] = True
            continue
        for a in range(A):
            outcomes = [(a, 1.0 - slip), ((a + 1) % 4, slip / 2), ((a + 3) % 4, slip / 2)]
            for direction, p in outcomes:
                if p == 0:
                    continue
                dr, dc = MOVES[direction]
                nr, nc = r + dr, c + dc
                if not (0 <= nr < H and 0 <= nc < W) or grid[nr, nc] == "#":
                    nr, nc = r, c
                target = index[(nr, nc)]
                reward = step + rewards.get(grid[nr, nc], 0.0)
                if not episodic and grid[nr, nc] in exits:
                    # Continuing version: collect the reward and reappear at the start.
                    for s0 in starts:
                        P[s, a, s0] += p / len(starts)
                        R[s, a, s0] = reward
                else:
                    P[s, a, target] += p
                    R[s, a, target] = reward
    cells = np.array([r * W + c for r, c in open_cells])
    mdp = MDP(P, R, gamma, start, terminal, (H, W), cells, {"layout": layout})
    mdp.check()
    return mdp


CLIFF = [
    "............",
    "............",
    "............",
    "SXXXXXXXXXXG",
]


def cliff_walking(gamma: float = 1.0) -> MDP:
    """Sutton & Barto, Example 6.6: −1 per step; stepping off the cliff costs −100 and sends you back to S.

    The cliff is not terminal, only the goal is.
    """
    H, W = len(CLIFF), len(CLIFF[0])
    S, A = H * W, 4
    P = np.zeros((S, A, S))
    R = np.zeros((S, A, S))
    terminal = np.zeros(S, bool)
    start_state = (H - 1) * W
    goal = H * W - 1
    terminal[goal] = True
    cliff = {(H - 1) * W + c for c in range(1, W - 1)}
    for s in range(S):
        if s == goal or s in cliff:
            # Cliff cells are never occupied (you bounce back to S), so give them a harmless self-loop.
            if s in cliff:
                P[s, :, start_state] = 1.0
            continue
        r, c = divmod(s, W)
        for a in range(A):
            dr, dc = MOVES[a]
            nr, nc = min(max(r + dr, 0), H - 1), min(max(c + dc, 0), W - 1)
            target = nr * W + nc
            if target in cliff:
                P[s, a, start_state] = 1.0
                R[s, a, start_state] = -100.0
            else:
                P[s, a, target] = 1.0
                R[s, a, target] = -1.0
    start = np.zeros(S)
    start[start_state] = 1.0
    mdp = MDP(P, R, gamma, start, terminal, (H, W), np.arange(S),
              {"layout": CLIFF, "cliff": sorted(cliff), "goal": goal, "start": start_state})
    mdp.check()
    return mdp


class TabularEnv:
    """Many independent copies of a finite MDP stepped together (one per random seed).

    Sampling uses the cumulative transition rows, so stochastic MDPs work as well as deterministic ones.
    """

    def __init__(self, mdp: MDP, n: int, rng: np.random.Generator):
        self.mdp, self.n, self.rng = mdp, n, rng
        self.cum = np.cumsum(mdp.P, axis=2)
        self.cum[..., -1] = np.where(mdp.terminal[:, None], 0.0, 1.0)
        self.start_cum = np.cumsum(mdp.start)

    def reset(self, mask: np.ndarray | None = None) -> np.ndarray:
        k = self.n if mask is None else int(mask.sum())
        return np.searchsorted(self.start_cum, self.rng.random(k), side="right")

    def step(self, s: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u = self.rng.random(len(s))[:, None]
        nxt = (self.cum[s, a] <= u).sum(axis=1)
        nxt = np.minimum(nxt, self.mdp.n_states - 1)
        reward = self.mdp.R[s, a, nxt]
        return nxt, reward, self.mdp.terminal[nxt]
