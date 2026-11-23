"""Dynamic programming: the Bellman optimality operator, value iteration and policy iteration.

    (T V)(s) = max_a Σ_s' P(s'|s,a) [R(s,a,s') + γ V(s')]

T is a γ-contraction in the sup norm, ‖TV − TU‖∞ ≤ γ ‖V − U‖∞ (proof in the README), so by Banach's fixed
point theorem it has exactly one fixed point V*, and V_{k+1} = T V_k converges to it from any start with
‖V_k − V*‖∞ ≤ γᵏ ‖V_0 − V*‖∞.
"""

from __future__ import annotations

import numpy as np

from rl.mdp import MDP


def q_backup(mdp: MDP, V: np.ndarray) -> np.ndarray:
    """Q(s, a) = Σ_s' P(s'|s,a) [R(s,a,s') + γ V(s')], for every state and action at once."""
    return mdp.expected_reward + mdp.gamma * mdp.P @ V


def bellman(mdp: MDP, V: np.ndarray) -> np.ndarray:
    """The optimality operator T, applied to one value function (S,) or a batch of them (S, k)."""
    if V.ndim == 1:
        return q_backup(mdp, V).max(axis=1)
    Q = mdp.expected_reward[..., None] + mdp.gamma * np.einsum("sat,tk->sak", mdp.P, V)
    return Q.max(axis=1)


def greedy(Q: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Greedy policy; ties go to the lowest action index so the result is deterministic."""
    best = Q.max(axis=1, keepdims=True)
    return np.argmax(Q >= best - tol, axis=1)


def value_iteration(mdp: MDP, V0: np.ndarray | None = None, tol: float = 1e-12, max_sweeps: int = 100_000,
                    keep: bool = False):
    """Iterate V ← TV until the update is below ``tol``.

    Returns (V, sweeps, history) where history is the list of iterates if ``keep`` else empty. The stopping
    rule uses the contraction too: ‖V_k − V*‖∞ ≤ γ/(1−γ) ‖V_k − V_{k−1}‖∞.
    """
    V = np.zeros(mdp.n_states) if V0 is None else np.array(V0, float)
    history = [V.copy()] if keep else []
    for k in range(1, max_sweeps + 1):
        new = bellman(mdp, V)
        delta = np.abs(new - V).max()
        V = new
        if keep:
            history.append(V.copy())
        if delta <= tol:
            return V, k, history
    return V, max_sweeps, history


def policy_evaluation(mdp: MDP, policy: np.ndarray) -> np.ndarray:
    """Solve V^π = r_π + γ P_π V^π exactly as a linear system.

    Terminal states are fixed at 0. With γ = 1 the system is singular unless every state reaches a terminal
    state under π (a *proper* policy); that raises ``ValueError``.
    """
    S = mdp.n_states
    idx = np.arange(S)
    P_pi = mdp.P[idx, policy]
    r_pi = mdp.expected_reward[idx, policy]
    live = ~mdp.terminal
    A = np.eye(live.sum()) - mdp.gamma * P_pi[np.ix_(live, live)]
    if mdp.gamma >= 1.0 and np.linalg.cond(A) > 1e12:
        raise ValueError("policy is improper: some state never reaches a terminal state")
    V = np.zeros(S)
    V[live] = np.linalg.solve(A, r_pi[live])
    return V


def proper_policy(mdp: MDP) -> np.ndarray:
    """A policy that reaches a terminal state, by shortest path over each action's most likely successor.

    Needed to start policy iteration when γ = 1, where an improper policy has no finite value.
    """
    nxt = mdp.P.argmax(axis=2)
    dist = np.where(mdp.terminal, 0.0, np.inf)
    for _ in range(mdp.n_states):
        new = np.where(mdp.terminal, 0.0, 1.0 + dist[nxt].min(axis=1))
        if np.array_equal(new, dist):
            break
        dist = new
    return np.argmin(dist[nxt], axis=1)


def policy_iteration(mdp: MDP, policy: np.ndarray | None = None, max_iter: int = 1000):
    """Alternate exact evaluation and greedy improvement until the policy stops changing.

    Returns (policy, V, iterations, values) where values[k] is V^{π_k}. Each V^{π_k} is at least as good as
    the last in every state (policy improvement theorem), and there are finitely many policies, so it stops.
    """
    if policy is None:
        policy = proper_policy(mdp) if mdp.gamma >= 1.0 else np.zeros(mdp.n_states, int)
    values = []
    for k in range(1, max_iter + 1):
        V = policy_evaluation(mdp, policy)
        values.append(V)
        new = greedy(q_backup(mdp, V))
        # Keep the old action on ties so the loop cannot cycle between equally good policies.
        Q = q_backup(mdp, V)
        idx = np.arange(mdp.n_states)
        keep = Q[idx, policy] >= Q[idx, new] - 1e-10
        new = np.where(keep, policy, new)
        if np.array_equal(new, policy):
            return policy, V, k, values
        policy = new
    return policy, V, max_iter, values


def optimal_values(mdp: MDP) -> np.ndarray:
    """V* to machine precision (policy iteration's exact solve, polished by a few Bellman sweeps)."""
    _, V, _, _ = policy_iteration(mdp)
    for _ in range(3):
        V = bellman(mdp, V)
    return V


def contraction_ratios(mdp: MDP, n: int = 2000, rng: np.random.Generator | None = None) -> np.ndarray:
    """‖TV − TU‖∞ / ‖V − U‖∞ for ``n`` random pairs, mixing scales and shapes of value functions.

    Pairs include wide Gaussians, heavy tails, tiny perturbations of V* and constant shifts, the last of
    which hit the bound exactly in a continuing MDP: T(V + c) = TV + γc.
    """
    rng = rng or np.random.default_rng(0)
    S = mdp.n_states
    Vstar = optimal_values(mdp)
    kinds = rng.integers(0, 4, n)
    scale = 10.0 ** rng.uniform(-3, 3, n)
    V = rng.normal(size=(S, n)) * scale
    U = rng.normal(size=(S, n)) * scale
    heavy = kinds == 1
    U[:, heavy] = V[:, heavy] + rng.standard_cauchy((S, heavy.sum()))
    near = kinds == 2
    V[:, near] = Vstar[:, None] + 1e-3 * rng.normal(size=(S, near.sum()))
    U[:, near] = Vstar[:, None] + 1e-3 * rng.normal(size=(S, near.sum()))
    shift = kinds == 3
    U[:, shift] = V[:, shift] + scale[shift]
    # Terminal states always map to 0, so make them agree before measuring the gap.
    V[mdp.terminal] = U[mdp.terminal] = 0.0
    num = np.abs(bellman(mdp, V) - bellman(mdp, U)).max(axis=0)
    den = np.abs(V - U).max(axis=0)
    return num / den
