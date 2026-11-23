"""The deadly triad: function approximation + bootstrapping + off-policy data can diverge.

Baird's counterexample (Sutton & Barto, Example 11.1). Seven states, eight weights, all rewards zero, so
the true value function is v ≡ 0 and is exactly representable. The behaviour policy b takes the *dashed*
action (to one of states 1–6 at random) with probability 6/7 and the *solid* action (to state 7) with
probability 1/7; the target policy π always takes solid. Off-policy semi-gradient TD(0),

    w ← w + α ρ [R + γ v̂(S′, w) − v̂(S, w)] ∇v̂(S, w),     ρ = π(A|S) / b(A|S),

drives ‖w‖ to infinity for any α > 0. Every update is a *semi*-gradient: it differentiates v̂(S) but treats
the target R + γ v̂(S′) as a constant even though it moves with w. Off-policy, that is not the gradient of
anything, and nothing stops the iteration from expanding.

The fix studied here is a target network: bootstrap from a frozen copy w⁻ and refresh it every K updates.
With w⁻ fixed, each inner phase *is* gradient descent on a weighted least-squares fit of v̂ to
R + γ v̂(S′, w⁻), so it converges; the outer loop is then v_{k+1} = Π T_π v_k, which contracts whenever the
projected operator Π T_π does. In Baird's problem the features can represent any value function, so
Π T_π = T_π, a γ-contraction, and the error goes to zero. ``w_2w`` is the honest counterpoint: a two-state
example where the features cannot represent the target, Π T_π expands, and a target network does not help.
"""

from __future__ import annotations

import numpy as np

GAMMA = 0.99


def baird_features() -> np.ndarray:
    X = np.zeros((7, 8))
    for i in range(6):
        X[i, i] = 2.0
        X[i, 7] = 1.0
    X[6, 6] = 1.0
    X[6, 7] = 2.0
    return X


BAIRD_W0 = np.array([1, 1, 1, 1, 1, 1, 10, 1], float)


def baird(steps: int = 1000, alpha: float = 0.01, target_every: int = 0, seeds: int = 20, seed: int = 0,
          expected: bool = False, gamma: float = GAMMA, record_every: int = 10) -> dict:
    """Off-policy semi-gradient TD(0) on Baird's counterexample, for many seeds at once.

    ``target_every = 0`` bootstraps from the live weights; K > 0 from a copy refreshed every K updates.
    ``expected = True`` replaces sampling by the expected update over the uniform state distribution
    (deterministic, so ``seeds`` is ignored). Returns weights and the RMS value error √(mean_s v̂(s)²)
    recorded every ``record_every`` updates.
    """
    X = baird_features()
    rng = np.random.default_rng(seed)
    n = 1 if expected else seeds
    w = np.tile(BAIRD_W0, (n, 1))
    w_target = w.copy()
    rec_steps, rec_err, rec_w = [], [], []
    s = rng.integers(0, 7, n)
    for t in range(steps + 1):
        if t % record_every == 0:
            v = w @ X.T
            rec_steps.append(t)
            rec_err.append(np.sqrt((v**2).mean(axis=1)))
            rec_w.append(w.copy())
        if t == steps:
            break
        boot = w_target if target_every else w
        if expected:
            # Under π every state moves to state 7; average the update over all seven states.
            target = gamma * (boot @ X[6])
            delta = target - w @ X.T                       # (1, 7)
            w = w + alpha * (delta @ X) / 7.0
        else:
            solid = rng.random(n) < 1.0 / 7.0
            nxt = np.where(solid, 6, rng.integers(0, 6, n))
            rho = np.where(solid, 7.0, 0.0)
            v_next = np.einsum("nk,nk->n", boot, X[nxt])
            v_now = np.einsum("nk,nk->n", w, X[s])
            delta = 0.0 + gamma * v_next - v_now
            w = w + alpha * (rho * delta)[:, None] * X[s]
            s = nxt
        if target_every and (t + 1) % target_every == 0:
            w_target = w.copy()
    return {"steps": np.array(rec_steps), "error": np.array(rec_err), "w": np.array(rec_w)}


def w_2w(steps: int = 200, alpha: float = 0.1, gamma: float = 0.9, target_every: int = 0) -> np.ndarray:
    """Tsitsiklis & Van Roy's two-state example, updated only from the first state.

    Features 1 and 2, so v̂ = (w, 2w); the first state leads to the second, reward 0. The TD update from the
    first state is w ← w + α(2γ w⁻ − w), and with w⁻ = w that grows whenever γ > 1/2. A target network turns
    it into w → 2γ w⁻ per refresh, which grows just the same: the best fit to the target is itself larger
    than the last one. Returns the weight after every update.
    """
    w = w_target = 1.0
    out = [w]
    for t in range(steps):
        boot = w_target if target_every else w
        w = w + alpha * (gamma * 2 * boot - w)
        if target_every and (t + 1) % target_every == 0:
            w_target = w
        out.append(w)
    return np.array(out)


def refresh_map(K: int, alpha: float = 0.01, gamma: float = GAMMA) -> np.ndarray:
    """The exact linear map v⁻ ↦ v⁺ that one target-network phase of K expected updates applies.

    The expected update is w ← (I − αC) w + α B w⁻ with C = XᵀX/7 and B = γ Xᵀ 1 x₇ᵀ / 7. Starting the phase
    at w = w⁻ and taking K steps gives w⁺ = M_K w⁻ with M_K = (I − αC)ᴷ + Σ_{j<K} (I − αC)ʲ α B. With K = 0
    this function instead returns the map of a single update that bootstraps from the live weights,
    I − αC + αB. Both are returned in value space, X M X⁺, which drops the one weight direction the
    features cannot see.
    """
    X = baird_features()
    C = X.T @ X / 7.0
    B = gamma * X.T @ np.ones((7, 1)) @ X[6:7] / 7.0
    I = np.eye(8)
    if K == 0:
        M = I - alpha * C + alpha * B
    else:
        step = I - alpha * C
        M = np.linalg.matrix_power(step, K)
        acc = np.zeros((8, 8))
        power = I.copy()
        for _ in range(K):
            acc += power
            power = power @ step
        M = M + acc @ (alpha * B)
    return X @ M @ np.linalg.pinv(X)


def spectral_radius(M: np.ndarray) -> float:
    return float(np.abs(np.linalg.eigvals(M)).max())
