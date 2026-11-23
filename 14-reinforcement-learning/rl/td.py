"""Tabular temporal-difference control: Q-learning, SARSA and expected SARSA.

All three update Q(s,a) ← Q(s,a) + α δ with a different TD error δ:

    Q-learning       δ = r + γ max_a' Q(s',a')          − Q(s,a)    (off-policy: learns the greedy policy)
    SARSA            δ = r + γ Q(s',a')                  − Q(s,a)    (on-policy: a' is the action actually taken)
    expected SARSA   δ = r + γ Σ_a' π(a'|s') Q(s',a')    − Q(s,a)

and at a terminal s' the bracketed future term is 0. Tabular Q-learning converges to Q* with probability 1
if every pair is visited infinitely often and Σα = ∞, Σα² < ∞ (Watkins & Dayan 1992); with a constant α it
hovers near Q* instead.

Every function here runs ``n`` independent learners at once, one per random seed, as rows of arrays.
"""

from __future__ import annotations

import numpy as np

from rl.mdp import MDP, TabularEnv

METHODS = ("q-learning", "sarsa", "expected-sarsa")


def epsilon_greedy(Q: np.ndarray, s: np.ndarray, eps: float, rng: np.random.Generator) -> np.ndarray:
    """ε-greedy actions for a batch of learners; ties broken uniformly at random.

    Breaking ties by index instead (argmax) makes an untrained agent always pick action 0, which in a
    gridworld means walking into the wall forever.
    """
    n = len(s)
    q = Q[np.arange(n), s]
    noise = rng.random(q.shape) * 1e-9
    greedy_a = np.argmax(q + noise * (q == q.max(axis=1, keepdims=True)), axis=1)
    explore = rng.random(n) < eps
    return np.where(explore, rng.integers(0, Q.shape[2], n), greedy_a)


def _policy_probs(Q_s: np.ndarray, eps: float) -> np.ndarray:
    A = Q_s.shape[1]
    best = Q_s == Q_s.max(axis=1, keepdims=True)
    return eps / A + (1 - eps) * best / best.sum(axis=1, keepdims=True)


def run(mdp: MDP, method: str, episodes: int = 500, seeds: int = 20, alpha: float = 0.5, eps: float = 0.1,
        seed: int = 0, max_steps: int = 10_000, visits_last: int = 0) -> dict:
    """Train ``seeds`` independent learners for ``episodes`` episodes each.

    Returns per-episode returns (seeds, episodes), episode lengths, final Q tables, and, if ``visits_last``
    is set, how often each state was visited during the last ``visits_last`` episodes (summed over seeds).
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    rng = np.random.default_rng(seed)
    env = TabularEnv(mdp, seeds, rng)
    S, A, gamma = mdp.n_states, mdp.n_actions, mdp.gamma
    Q = np.zeros((seeds, S, A))
    rows = np.arange(seeds)
    s = env.reset()
    a = epsilon_greedy(Q, s, eps, rng)
    done_eps = np.zeros(seeds, int)
    ret = np.zeros(seeds)
    length = np.zeros(seeds, int)
    returns = np.zeros((seeds, episodes))
    lengths = np.zeros((seeds, episodes), int)
    visits = np.zeros(S)
    falls = np.zeros(S)
    while (done_eps < episodes).any():
        active = done_eps < episodes
        s2, r, term = env.step(s, a)
        a2 = epsilon_greedy(Q, s2, eps, rng)
        future = Q[rows, s2]
        if method == "q-learning":
            boot = future.max(axis=1)
        elif method == "sarsa":
            boot = future[rows, a2]
        else:
            boot = (_policy_probs(future, eps) * future).sum(axis=1)
        target = r + gamma * np.where(term, 0.0, boot)
        delta = target - Q[rows, s, a]
        Q[rows, s, a] += alpha * delta * active
        ret += r
        length += 1
        if visits_last:
            late = active & (done_eps >= episodes - visits_last)
            np.add.at(visits, s2[late], 1)
            # A large penalty marks a fall (the cliff); count where it was taken from.
            np.add.at(falls, s[late & (r <= -100)], 1)
        ended = (term | (length >= max_steps)) & active
        for i in np.flatnonzero(ended):
            returns[i, done_eps[i]] = ret[i]
            lengths[i, done_eps[i]] = length[i]
        done_eps += ended
        ret[ended] = 0.0
        length[ended] = 0
        if ended.any():
            s2 = s2.copy()
            s2[ended] = env.reset(ended)
            a2[ended] = epsilon_greedy(Q[ended], s2[ended], eps, rng)
        s, a = s2, a2
    out = {"returns": returns, "lengths": lengths, "Q": Q}
    if visits_last:
        out["visits"] = visits
        out["falls"] = falls
    return out


def greedy_path(mdp: MDP, Q: np.ndarray, max_steps: int = 200) -> list[int]:
    """Follow the greedy policy of one Q table from the start (deterministic MDPs)."""
    s = int(np.argmax(mdp.start))
    path = [s]
    for _ in range(max_steps):
        if mdp.terminal[s]:
            break
        a = int(np.argmax(Q[s]))
        s = int(np.argmax(mdp.P[s, a]))
        path.append(s)
    return path


def band(x: np.ndarray, window: int = 10, z: float = 1.96) -> dict:
    """Moving-average curve across episodes, with mean and 95% confidence band across seeds."""
    kernel = np.ones(window) / window
    smooth = np.array([np.convolve(row, kernel, mode="valid") for row in x])
    mean = smooth.mean(axis=0)
    half = z * smooth.std(axis=0, ddof=1) / np.sqrt(len(x))
    return {"mean": mean, "lo": mean - half, "hi": mean + half}
