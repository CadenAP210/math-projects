import numpy as np
import pytest

from rl.dp import (bellman, contraction_ratios, greedy, optimal_values, policy_evaluation, policy_iteration,
                   q_backup, value_iteration)
from rl.mdp import cliff_walking, gridworld

LAYOUT = [
    "S...#....",
    ".##.#.##.",
    "....X..#G",
    ".#.##.##.",
    ".........",
]


@pytest.fixture(params=[False, True], ids=["continuing", "episodic"])
def grid(request):
    return gridworld(LAYOUT, gamma=0.9, slip=0.2, episodic=request.param)


def test_transition_rows(grid):
    grid.check()
    assert grid.n_states == sum(row.count(".") + row.count("S") + row.count("G") + row.count("X") for row in LAYOUT)


def test_value_iteration_reaches_the_fixed_point(grid):
    V, sweeps, _ = value_iteration(grid)
    assert np.abs(bellman(grid, V) - V).max() < 1e-11
    assert np.allclose(V, optimal_values(grid), atol=1e-10)


def test_terminal_states_are_worth_zero():
    g = gridworld(LAYOUT, gamma=0.9, slip=0.2, episodic=True)
    V = optimal_values(g)
    assert np.all(V[g.terminal] == 0.0)
    assert np.all(bellman(g, np.full(g.n_states, 123.0))[g.terminal] == 0.0)


def test_error_shrinks_by_at_least_gamma_every_sweep(grid):
    Vstar = optimal_values(grid)
    _, _, hist = value_iteration(grid, keep=True, tol=1e-13)
    err = np.array([np.abs(h - Vstar).max() for h in hist])
    err = err[err > 1e-11]
    assert np.all(err[1:] <= grid.gamma * err[:-1] + 1e-12)


def test_continuing_rate_is_exactly_gamma():
    # A process that never ends cannot leak error into terminal states, so the rate approaches γ itself.
    for gamma in (0.5, 0.8, 0.9, 0.95):
        g = gridworld(LAYOUT, gamma=gamma, slip=0.2)
        Vstar = optimal_values(g)
        _, _, hist = value_iteration(g, keep=True, tol=1e-13)
        err = np.array([np.abs(h - Vstar).max() for h in hist])
        err = err[err > 1e-10]
        # Once the greedy policy settles, the error evolves as e ← γ P e and P e tends to a constant.
        rate = err[-1] / err[-2]
        assert abs(rate - gamma) < 0.005 * gamma


def test_contraction_inequality_on_random_value_functions(grid):
    r = contraction_ratios(grid, n=4000, rng=np.random.default_rng(1))
    assert r.max() <= grid.gamma + 1e-12
    # Constant shifts make the inequality an equality, so the bound cannot be improved.
    assert r.max() >= grid.gamma - 1e-9


def test_policy_iteration_matches_value_iteration(grid):
    policy, V, iters, values = policy_iteration(grid)
    assert np.allclose(V, optimal_values(grid), atol=1e-9)
    assert iters < 15
    # Policy improvement theorem: each policy is at least as good as the last, in every state.
    for a, b in zip(values, values[1:]):
        assert np.all(b >= a - 1e-9)
    Q = q_backup(grid, V)
    assert np.allclose(Q[np.arange(grid.n_states), policy], Q.max(axis=1))


def test_improper_policy_is_rejected_when_undiscounted():
    c = cliff_walking()
    with pytest.raises(ValueError):
        policy_evaluation(c, np.zeros(c.n_states, int))     # always "up": never reaches the goal


def test_cliff_optimum_is_the_edge():
    c = cliff_walking()
    W = 12
    # Start from the long safe route (up to the top row, along it, then down) and let PI improve it.
    safe = np.zeros(c.n_states, int)                       # up, in rows 1–3
    safe[:W] = 1                                            # right, along the top row
    safe[[r * W + W - 1 for r in range(3)]] = 2             # down the last column
    _, V0, _, _ = policy_iteration(c, policy=safe, max_iter=1)
    policy, V, iters, _ = policy_iteration(c, policy=safe)
    start = c.info["start"]
    assert V0[start] == -17.0
    assert V[start] == -13.0
    assert iters > 1
    assert np.all(policy[2 * W:2 * W + 11] == 1)            # run right along the row above the cliff


def test_greedy_breaks_ties_deterministically():
    Q = np.array([[1.0, 1.0, 0.0], [0.0, 2.0, 2.0]])
    assert list(greedy(Q)) == [0, 1]
