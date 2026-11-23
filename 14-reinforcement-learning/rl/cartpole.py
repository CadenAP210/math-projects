"""CartPole, vectorized: many carts stepped at once with NumPy.

The dynamics, constants, thresholds and reward match Gymnasium's CartPole-v1 (Barto, Sutton & Anderson
1983, with the corrected pole equation of Florian 2007), integrated with explicit Euler at τ = 0.02 s. The
state is (x, ẋ, θ, θ̇); action 0 pushes left with 10 N and action 1 pushes right. Each step pays +1,
including the step that ends the episode. An episode *terminates* when |θ| > 12° or |x| > 2.4 and is
*truncated* (time limit, not failure) after 500 steps.

Termination and truncation must be treated differently when bootstrapping: a terminated state has future
value 0, but a truncated one does not, because the pole was still up.
"""

from __future__ import annotations

import numpy as np

GRAVITY = 9.8
MASS_CART = 1.0
MASS_POLE = 0.1
TOTAL_MASS = MASS_CART + MASS_POLE
HALF_LENGTH = 0.5
POLE_MOMENT = MASS_POLE * HALF_LENGTH
FORCE = 10.0
TAU = 0.02
THETA_LIMIT = 12 * 2 * np.pi / 360
X_LIMIT = 2.4
MAX_STEPS = 500


def dynamics(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """One Euler step for a batch of states (n, 4)."""
    x, x_dot, theta, theta_dot = state.T
    force = np.where(action == 1, FORCE, -FORCE)
    cos, sin = np.cos(theta), np.sin(theta)
    temp = (force + POLE_MOMENT * theta_dot**2 * sin) / TOTAL_MASS
    theta_acc = (GRAVITY * sin - cos * temp) / (HALF_LENGTH * (4.0 / 3.0 - MASS_POLE * cos**2 / TOTAL_MASS))
    x_acc = temp - POLE_MOMENT * theta_acc * cos / TOTAL_MASS
    return np.stack([
        x + TAU * x_dot,
        x_dot + TAU * x_acc,
        theta + TAU * theta_dot,
        theta_dot + TAU * theta_acc,
    ], axis=1)


def failed(state: np.ndarray) -> np.ndarray:
    return (np.abs(state[:, 0]) > X_LIMIT) | (np.abs(state[:, 2]) > THETA_LIMIT)


class CartPole:
    """``n`` carts with automatic reset.

    ``step`` returns (next_obs, reward, terminated, truncated, final_obs): when an episode ends its cart is
    reset at once, ``next_obs`` is the fresh start and ``final_obs`` holds the state it ended in (needed to
    bootstrap through a truncation).
    """

    def __init__(self, n: int, rng: np.random.Generator):
        self.n, self.rng = n, rng
        self.state = self._fresh(n)
        self.t = np.zeros(n, int)
        self.episode_return = np.zeros(n)
        self.finished: list[tuple[int, float]] = []    # (global step, return) of each completed episode
        self.steps = 0

    def _fresh(self, k: int) -> np.ndarray:
        return self.rng.uniform(-0.05, 0.05, size=(k, 4))

    def step(self, action: np.ndarray):
        nxt = dynamics(self.state, action)
        self.t += 1
        self.steps += self.n
        terminated = failed(nxt)
        truncated = (self.t >= MAX_STEPS) & ~terminated
        reward = np.ones(self.n)
        self.episode_return += reward
        final = nxt.copy()
        ended = terminated | truncated
        for i in np.flatnonzero(ended):
            self.finished.append((self.steps, float(self.episode_return[i])))
        if ended.any():
            nxt[ended] = self._fresh(int(ended.sum()))
            self.t[ended] = 0
            self.episode_return[ended] = 0.0
        self.state = nxt
        return nxt.copy(), reward, terminated, truncated, final
