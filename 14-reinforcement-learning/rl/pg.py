"""Policy gradients on CartPole: REINFORCE with a learned baseline, and PPO (the stretch goal).

Policy-gradient theorem (derivation in the README). For J(θ) = E_τ[Σ_t γᵗ r_t],

    ∇J(θ) = E[ Σ_t ∇log π_θ(a_t|s_t) · (G_t − b(s_t)) ],   G_t = Σ_{k≥t} γ^{k−t} r_k

Rewards before t cannot depend on a_t, which is why only the reward-to-go G_t appears, and any baseline
b(s_t) that does not depend on a_t leaves the expectation unchanged because E_a[∇log π(a|s)] = ∇Σ_a π = 0.
The baseline only lowers the variance. Here b is a second network V_φ fitted to the returns.

PPO maximizes the clipped surrogate E[min(ρ A, clip(ρ, 1−ε, 1+ε) A)], ρ = π_θ(a|s)/π_old(a|s), with
generalized advantage estimates. Where the clipped term wins, it is constant in θ and contributes no
gradient, so the loss is −mean(m·ρ·A) with m = 1 exactly where the unclipped term is the minimum.
"""

from __future__ import annotations

import time

import numpy as np

from rl import cartpole
from rl.nets import Adam, Net, Tensor, log_softmax, one_hot, softmax


def _sample(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return (rng.random(len(probs)) > probs[:, 0]).astype(int)    # two actions


class Agent:
    def __init__(self, rng: np.random.Generator, hidden: int = 64):
        self.policy = Net([4, hidden, hidden, 2], rng, out_scale=0.01)
        self.value = Net([4, hidden, hidden, 1], rng, out_scale=1.0)

    def act(self, obs: np.ndarray, rng: np.random.Generator, greedy: bool = False) -> np.ndarray:
        probs = softmax(self.policy.numpy_forward(obs))
        return probs.argmax(axis=1) if greedy else _sample(probs, rng)

    def log_probs(self, obs: np.ndarray, actions: np.ndarray) -> Tensor:
        return (log_softmax(self.policy.forward(obs)) * Tensor(one_hot(actions, 2))).sum(axis=1)


def evaluate(agent: Agent, episodes: int = 20, seed: int = 123, greedy: bool = True) -> np.ndarray:
    """Returns of complete episodes under the current policy, all run at once."""
    rng = np.random.default_rng(seed)
    state = rng.uniform(-0.05, 0.05, size=(episodes, 4))
    alive = np.ones(episodes, bool)
    ret = np.zeros(episodes)
    for _ in range(cartpole.MAX_STEPS):
        a = agent.act(state, rng, greedy=greedy)
        state = cartpole.dynamics(state, a)
        ret += alive
        alive &= ~cartpole.failed(state)
        if not alive.any():
            break
    return ret


def reinforce(seed: int = 0, total_steps: int = 200_000, **kw) -> dict:
    """REINFORCE: each update uses ``batch`` complete episodes and their Monte Carlo returns-to-go."""
    for agent, finished in reinforce_iter(seed, total_steps, **kw):
        pass
    return {"agent": agent, "episodes": finished}


def reinforce_iter(seed: int = 0, total_steps: int = 200_000, batch: int = 8, gamma: float = 0.99,
                   lr_pi: float = 5e-3, lr_v: float = 1e-2, baseline: bool = True):
    """The same, one update at a time: yields (agent, finished episodes) after every update."""
    rng = np.random.default_rng(seed)
    agent = Agent(rng)
    opt_pi = Adam(agent.policy.parameters(), lr=lr_pi)
    opt_v = Adam(agent.value.parameters(), lr=lr_v)
    steps, finished = 0, []
    while steps < total_steps:
        state = rng.uniform(-0.05, 0.05, size=(batch, 4))
        alive = np.ones(batch, bool)
        obs, acts, rews, mask = [], [], [], []
        for _ in range(cartpole.MAX_STEPS):
            a = agent.act(state, rng)
            obs.append(state)
            acts.append(a)
            mask.append(alive.copy())
            state = cartpole.dynamics(state, a)
            rews.append(alive.astype(float))
            alive = alive & ~cartpole.failed(state)
            if not alive.any():
                break
        M = np.array(mask)                                 # (T, batch): step t belongs to an episode
        Rw = np.array(rews)
        G = np.zeros_like(Rw)
        running = np.zeros(batch)
        for t in range(len(Rw) - 1, -1, -1):
            running = Rw[t] + gamma * running
            G[t] = running
        lengths = M.sum(axis=0)
        for L in lengths:
            steps += int(L)
            finished.append((steps, float(L)))
        X = np.array(obs)[M]
        A = np.array(acts)[M]
        returns = G[M]
        if baseline:
            adv = returns - agent.value.numpy_forward(X)[:, 0]
        else:
            adv = returns.copy()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        opt_pi.zero_grad()
        loss = -(agent.log_probs(X, A) * Tensor(adv)).mean()
        loss.backward()
        opt_pi.step()
        if baseline:
            opt_v.zero_grad()
            err = agent.value.forward(X).reshape(-1) - Tensor(returns)
            (err * err).mean().backward()
            opt_v.step()
        yield agent, finished


def gae(rewards, values, next_values, terminated, ended, gamma, lam):
    """Generalized advantage estimation over a (T, n) rollout.

    δ_t = r_t + γ V(s_{t+1})(1 − terminated) − V(s_t), and the sum Â_t = Σ (γλ)^k δ_{t+k} stops at every
    episode boundary. ``next_values`` already holds V(final state) where an episode was truncated.
    """
    T = len(rewards)
    adv = np.zeros_like(rewards)
    running = np.zeros(rewards.shape[1])
    for t in range(T - 1, -1, -1):
        delta = rewards[t] + gamma * next_values[t] * (1 - terminated[t]) - values[t]
        running = delta + gamma * lam * (1 - ended[t]) * running
        adv[t] = running
    return adv


def ppo(seed: int = 0, total_steps: int = 200_000, **kw) -> dict:
    clip_fraction = []
    for agent, finished, frac in ppo_iter(seed, total_steps, **kw):
        clip_fraction.append(frac)
    return {"agent": agent, "episodes": finished, "clip_fraction": clip_fraction}


def ppo_iter(seed: int = 0, total_steps: int = 200_000, n_envs: int = 8, horizon: int = 128, epochs: int = 10,
             minibatch: int = 256, gamma: float = 0.99, lam: float = 0.95, clip: float = 0.2, lr: float = 1e-3,
             anneal: bool = True, hidden: int = 64, forget_termination: bool = False):
    """PPO one iteration at a time; yields (agent, finished episodes, clip fraction).

    ``forget_termination`` reproduces the classic bug of bootstrapping from the state a failed episode
    ended in, as if it had only been truncated. In CartPole every step pays +1, so falling is bad *only*
    because the rewards stop; with the bug, failing looks as valuable as balancing.
    """
    rng = np.random.default_rng(seed)
    agent = Agent(rng, hidden=hidden)
    opt_pi = Adam(agent.policy.parameters(), lr=lr)
    opt_v = Adam(agent.value.parameters(), lr=lr)
    env = cartpole.CartPole(n_envs, rng)
    obs = env.state.copy()
    while env.steps < total_steps:
        if anneal:
            # Shrink the step size linearly to zero; late large steps are what knock a solved policy over.
            opt_pi.lr = opt_v.lr = lr * max(0.0, 1.0 - env.steps / total_steps)
        O = np.zeros((horizon, n_envs, 4))
        Act = np.zeros((horizon, n_envs), int)
        Logp = np.zeros((horizon, n_envs))
        Rw = np.zeros((horizon, n_envs))
        Term = np.zeros((horizon, n_envs))
        End = np.zeros((horizon, n_envs))
        NextV = np.zeros((horizon, n_envs))
        for t in range(horizon):
            probs = softmax(agent.policy.numpy_forward(obs))
            a = _sample(probs, rng)
            O[t], Act[t], Logp[t] = obs, a, np.log(probs[np.arange(n_envs), a])
            nxt, r, term, trunc, final = env.step(a)
            Rw[t], Term[t], End[t] = r, term, term | trunc
            # Value of the true next state: the final state where the episode ended, else the new obs.
            NextV[t] = agent.value.numpy_forward(np.where((term | trunc)[:, None], final, nxt))[:, 0]
            obs = nxt
        V = agent.value.numpy_forward(O.reshape(-1, 4))[:, 0].reshape(horizon, n_envs)
        adv = gae(Rw, V, NextV, np.zeros_like(Term) if forget_termination else Term, End, gamma, lam)
        ret = adv + V
        X, A_, LP, ADV, RET = (O.reshape(-1, 4), Act.reshape(-1), Logp.reshape(-1), adv.reshape(-1),
                               ret.reshape(-1))
        n = len(X)
        clipped = 0
        for _ in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, minibatch):
                idx = order[start:start + minibatch]
                a_mb = (ADV[idx] - ADV[idx].mean()) / (ADV[idx].std() + 1e-8)
                logp = agent.log_probs(X[idx], A_[idx])
                ratio = (logp - Tensor(LP[idx])).exp()
                r_np = ratio.data
                # The unclipped term is the minimum unless the ratio has left [1−ε, 1+ε] in the direction
                # the advantage rewards; there the objective is flat and the gradient is zero.
                active = ~(((a_mb > 0) & (r_np > 1 + clip)) | ((a_mb < 0) & (r_np < 1 - clip)))
                clipped += int((~active).sum())
                opt_pi.zero_grad()
                (-(ratio * Tensor(a_mb * active)).mean()).backward()
                opt_pi.step()
                opt_v.zero_grad()
                err = agent.value.forward(X[idx]).reshape(-1) - Tensor(RET[idx])
                (err * err).mean().backward()
                opt_v.step()
        yield agent, env.finished, clipped / (n * epochs)


def curve(episodes: list[tuple[int, float]], grid: np.ndarray, window: int = 10) -> np.ndarray:
    """Mean return of the last ``window`` episodes finished by each step count on ``grid``."""
    if not episodes:
        return np.zeros(len(grid))
    steps = np.array([e[0] for e in episodes])
    rets = np.array([e[1] for e in episodes])
    out = np.zeros(len(grid))
    for i, g in enumerate(grid):
        k = np.searchsorted(steps, g, side="right")
        out[i] = rets[max(0, k - window):k].mean() if k else np.nan
    return out


if __name__ == "__main__":
    for fn in (reinforce, ppo):
        t = time.time()
        res = fn(seed=0, total_steps=150_000)
        grid = np.linspace(10_000, 150_000, 8)
        print(fn.__name__, f"{time.time() - t:.1f}s", np.round(curve(res["episodes"], grid)), evaluate(res["agent"]).mean())


def rollout_episodes(agent: Agent, episodes: int, rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
    """Complete episodes (states, actions) under the agent's stochastic policy."""
    state = rng.uniform(-0.05, 0.05, size=(episodes, 4))
    alive = np.ones(episodes, bool)
    obs, acts, mask = [], [], []
    for _ in range(cartpole.MAX_STEPS):
        a = agent.act(state, rng)
        obs.append(state)
        acts.append(a)
        mask.append(alive.copy())
        state = cartpole.dynamics(state, a)
        alive = alive & ~cartpole.failed(state)
        if not alive.any():
            break
    O, A, M = np.array(obs), np.array(acts), np.array(mask)
    return [(O[M[:, i], i], A[M[:, i], i]) for i in range(episodes)]


def gradient_samples(agent: Agent, episodes: int = 300, gamma: float = 0.99, seed: int = 7) -> dict:
    """Per-episode policy-gradient estimates with and without the learned baseline, on the same episodes.

    g = Σ_t ∇log π(a_t|s_t) (G_t − b(s_t)). No normalization, so these are the raw estimators whose
    expectation the policy-gradient theorem describes. Pairing the two on identical episodes isolates
    the baseline's effect: same mean, smaller variance.
    """
    rng = np.random.default_rng(seed)
    params = agent.policy.parameters()
    out = {"plain": [], "baseline": []}
    for X, A in rollout_episodes(agent, episodes, rng):
        # Reward-to-go with +1 per step: G_t = (1 − γ^{T−t}) / (1 − γ).
        G = (1 - gamma ** (len(X) - np.arange(len(X)))) / (1 - gamma)
        b = agent.value.numpy_forward(X)[:, 0]
        for name, weight in (("plain", G), ("baseline", G - b)):
            for p in params:
                p.grad = None
            (agent.log_probs(X, A) * Tensor(weight)).sum().backward()
            out[name].append(np.concatenate([p.grad.data.ravel() for p in params]))
    res = {}
    for name, g in out.items():
        g = np.array(g)
        res[name] = {"mean": g.mean(axis=0), "variance": float(g.var(axis=0, ddof=1).sum()),
                     "stderr": g.std(axis=0, ddof=1) / np.sqrt(len(g))}
    return res
