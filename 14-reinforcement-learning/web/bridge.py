"""The page's entry points. Every number the page shows comes from the rl package through here."""

from __future__ import annotations

import json
import time

import numpy as np

from rl import cartpole
from rl.dp import contraction_ratios, greedy, optimal_values, policy_iteration, q_backup, value_iteration
from rl.mdp import TabularEnv, cliff_walking, gridworld
from rl.offpolicy import baird, refresh_map, spectral_radius
from rl.pg import Agent, ppo_iter, reinforce_iter
from rl.td import epsilon_greedy

STATE: dict = {}
REWARDS = {"G": 1.0, "g": 0.5, "X": -1.0}


def warm() -> dict:
    t = time.perf_counter()
    g = gridworld(["S.G"], gamma=0.9)
    value_iteration(g)
    return {"ms": (time.perf_counter() - t) * 1000}


# --------------------------------------------------------------------------- value iteration on the maze


def _grid(layout, gamma, slip, episodic):
    return gridworld(layout, gamma=gamma, slip=slip, rewards=REWARDS, episodic=episodic)


def grid_solve(layout: list[str], gamma: float = 0.9, slip: float = 0.2, episodic: bool = False,
               max_sweeps: int = 800, frames: int = 200) -> dict:
    """Value iteration with every iterate kept: the page animates the first ``frames`` sweeps and plots
    the error of all of them."""
    t = time.perf_counter()
    g = _grid(layout, gamma, slip, episodic)
    Vstar = optimal_values(g)
    _, sweeps, hist = value_iteration(g, keep=True, tol=1e-12, max_sweeps=max_sweeps)
    H = np.array(hist)                                                  # (k+1, S)
    Q = g.expected_reward[None] + gamma * np.einsum("sat,kt->ksa", g.P, H)
    best = Q.max(axis=2, keepdims=True)
    policies = np.argmax(Q >= best - 1e-9, axis=2)
    err = np.abs(H - Vstar).max(axis=1)
    pi_policy, _, pi_iters, _ = policy_iteration(g)
    return {
        "shape": list(g.shape), "cells": g.cells.tolist(), "start": int(np.argmax(g.start)),
        "terminal": g.terminal.tolist(),
        "values": np.round(H[:frames + 1], 4).tolist(),
        "policies": ["".join(map(str, p)) for p in policies[:frames + 1]],
        "errors": err.tolist(),
        "vstar": np.round(Vstar, 6).tolist(),
        "policy": greedy(q_backup(g, Vstar)).tolist(),
        "sweeps": int(sweeps), "pi_iterations": int(pi_iters),
        "ms": (time.perf_counter() - t) * 1000,
    }


def contraction(layout: list[str], gamma: float = 0.9, slip: float = 0.2, episodic: bool = False,
                n: int = 2000, seed: int = 0) -> dict:
    g = _grid(layout, gamma, slip, episodic)
    r = contraction_ratios(g, n=n, rng=np.random.default_rng(seed))
    return {"ratios": np.round(r, 6).tolist(), "max": float(r.max()), "gamma": gamma,
            "violations": int((r > gamma + 1e-12).sum())}


# --------------------------------------------------------------------------- the cliff, live


class _Learner:
    def __init__(self, mdp, method, seed, alpha, eps):
        self.mdp, self.method, self.alpha, self.eps = mdp, method, alpha, eps
        self.rng = np.random.default_rng(seed)
        self.env = TabularEnv(mdp, 1, self.rng)
        self.Q = np.zeros((1, mdp.n_states, mdp.n_actions))
        self.s = self.env.reset()
        self.a = epsilon_greedy(self.Q, self.s, eps, self.rng)
        self.ret = 0.0
        self.returns: list[float] = []

    def step(self):
        m, Q, rng = self.mdp, self.Q, self.rng
        s2, r, term = self.env.step(self.s, self.a)
        a2 = epsilon_greedy(Q, s2, self.eps, rng)
        future = Q[0, s2[0]]
        boot = future.max() if self.method == "q-learning" else future[a2[0]]
        target = r[0] + m.gamma * (0.0 if term[0] else boot)
        Q[0, self.s[0], self.a[0]] += self.alpha * (target - Q[0, self.s[0], self.a[0]])
        self.ret += r[0]
        fell = r[0] <= -100
        attempted = int(self.s[0] + 12) if fell else -1
        if term[0]:
            self.returns.append(self.ret)
            self.ret = 0.0
            s2 = self.env.reset()
            a2 = epsilon_greedy(Q, s2, self.eps, rng)
        self.s, self.a = s2, a2
        return int(self.s[0]), attempted


def cliff_start(seed: int = 0, alpha: float = 0.5, eps: float = 0.1) -> dict:
    mdp = cliff_walking()
    STATE["cliff"] = {m: _Learner(mdp, m, seed + i, alpha, eps) for i, m in enumerate(("q-learning", "sarsa"))}
    return {"start": mdp.info["start"], "goal": mdp.info["goal"], "cliff": mdp.info["cliff"]}


def cliff_steps(n: int = 40) -> dict:
    out = {}
    for name, L in STATE["cliff"].items():
        before = len(L.returns)
        path, falls = [], []
        for _ in range(n):
            s, fell = L.step()
            path.append(s)
            falls.append(fell)          # −1, or the cliff square it stepped into on this step
        out[name] = {
            "path": path, "fell": falls, "new_returns": L.returns[before:], "episodes": len(L.returns),
            # −1 where every action is still tied (never tried), so the page draws no arrow there.
            "greedy": np.where(np.ptp(L.Q[0], axis=1) > 0, L.Q[0].argmax(axis=1), -1).tolist(), "value": np.round(L.Q[0].max(axis=1), 2).tolist(),
        }
    return out


# --------------------------------------------------------------------------- CartPole


def cart_start(weights: list | None = None, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    agent = Agent(rng)
    if weights is not None:
        agent.policy.set(weights)
    STATE["cart"] = {"agent": agent, "rng": rng, "state": rng.uniform(-0.05, 0.05, size=(1, 4)), "t": 0,
                     "falls": 0, "best": 0}
    return {"state": STATE["cart"]["state"][0].tolist()}


def cart_set_weights(weights: list) -> dict:
    STATE["cart"]["agent"].policy.set(weights)
    return {}


def cart_steps(n: int = 25, nudge: float = 0.0) -> dict:
    c = STATE["cart"]
    states, actions, resets = [], [], []
    if nudge:
        c["state"][0, 3] += nudge
    for i in range(n):
        a = c["agent"].act(c["state"], c["rng"], greedy=False)
        c["state"] = cartpole.dynamics(c["state"], a)
        c["t"] += 1
        states.append(c["state"][0].tolist())
        actions.append(int(a[0]))
        if cartpole.failed(c["state"])[0] or c["t"] >= cartpole.MAX_STEPS:
            if c["t"] < cartpole.MAX_STEPS:
                c["falls"] += 1
            c["best"] = max(c["best"], c["t"])
            resets.append(i)
            c["state"] = c["rng"].uniform(-0.05, 0.05, size=(1, 4))
            c["t"] = 0
    return {"states": states, "actions": actions, "resets": resets, "t": c["t"], "falls": c["falls"],
            "best": max(c["best"], c["t"])}


def train_start(method: str = "ppo", seed: int = 0, total_steps: int = 120_000) -> dict:
    gen = ppo_iter(seed, total_steps) if method == "ppo" else reinforce_iter(seed, total_steps)
    STATE["train"] = {"gen": gen, "sent": 0, "agent": None, "done": False, "method": method,
                      "total": total_steps, "started": time.perf_counter()}
    return {}


def train_step(budget_ms: float = 250.0, with_weights: bool = True) -> dict:
    tr = STATE["train"]
    t = time.perf_counter()
    finished = []
    while not tr["done"] and (time.perf_counter() - t) * 1000 < budget_ms:
        try:
            item = next(tr["gen"])
        except StopIteration:
            tr["done"] = True
            break
        tr["agent"], finished = item[0], item[1]
    new = finished[tr["sent"]:] if finished else []
    tr["sent"] += len(new)
    steps = new[-1][0] if new else None
    out = {"episodes": new, "done": tr["done"], "steps": steps, "total": tr["total"],
           "seconds": time.perf_counter() - tr["started"]}
    if with_weights and tr["agent"] is not None:
        out["weights"] = tr["agent"].policy.get()
    return out


# --------------------------------------------------------------------------- Baird


def baird_run(K: int = 0, steps: int = 30_000, seeds: int = 20, record_every: int = 250) -> dict:
    t = time.perf_counter()
    r = baird(steps=steps, target_every=K, seeds=seeds, record_every=record_every)
    err = np.log10(np.maximum(r["error"], 1e-12))
    rho = spectral_radius(refresh_map(K))
    return {"steps": r["steps"].tolist(), "median": np.median(err, axis=1).tolist(),
            "lo": np.percentile(err, 10, axis=1).tolist(), "hi": np.percentile(err, 90, axis=1).tolist(),
            "radius": rho, "per_step": rho ** (1 / max(K, 1)), "final": float(np.median(r["error"][-1])),
            "ms": (time.perf_counter() - t) * 1000}


ENDPOINTS = {f.__name__: f for f in (warm, grid_solve, contraction, cliff_start, cliff_steps, cart_start,
                                     cart_set_weights, cart_steps, train_start, train_step, baird_run)}


def dispatch(fn: str, args_json: str) -> str:
    return json.dumps(ENDPOINTS[fn](**json.loads(args_json)))
