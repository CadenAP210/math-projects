import numpy as np

from rl.dp import optimal_values, q_backup
from rl.mdp import TabularEnv, cliff_walking, gridworld
from rl.td import band, epsilon_greedy, greedy_path, run


def test_epsilon_greedy_breaks_ties_at_random():
    rng = np.random.default_rng(0)
    Q = np.zeros((4000, 1, 4))
    a = epsilon_greedy(Q, np.zeros(4000, int), 0.0, rng)
    counts = np.bincount(a, minlength=4)
    assert counts.min() > 850


def test_epsilon_greedy_explores_at_rate_epsilon():
    rng = np.random.default_rng(1)
    Q = np.zeros((20000, 1, 4))
    Q[:, 0, 2] = 1.0
    a = epsilon_greedy(Q, np.zeros(20000, int), 0.2, rng)
    assert abs((a != 2).mean() - 0.2 * 3 / 4) < 0.01


def test_sampled_transitions_follow_P():
    g = gridworld(["S..", ".#.", "..G"], slip=0.4)
    env = TabularEnv(g, 50000, np.random.default_rng(2))
    s = np.zeros(50000, int)
    a = np.ones(50000, int)
    nxt, _, _ = env.step(s, a)
    freq = np.bincount(nxt, minlength=g.n_states) / 50000
    assert np.allclose(freq, g.P[0, 1], atol=0.01)


def test_cliff_walking_reproduces_sutton_and_barto():
    c = cliff_walking()
    q = run(c, "q-learning", episodes=500, seeds=20)
    s = run(c, "sarsa", episodes=500, seeds=20)
    q_late, s_late = q["returns"][:, -100:].mean(), s["returns"][:, -100:].mean()
    # Q-learning learns the optimal edge path but its exploratory steps fall off; SARSA learns to keep away.
    assert -60 < q_late < -40
    assert -35 < s_late < -15
    assert s_late > q_late + 10
    assert sum(len(greedy_path(c, Q)) - 1 == 13 for Q in q["Q"]) >= 18


def test_q_learning_converges_to_q_star_on_a_deterministic_mdp():
    g = gridworld(["S..#", "...G", "X..."], gamma=0.9, episodic=True)
    out = run(g, "q-learning", episodes=3000, seeds=4, alpha=0.5, eps=0.5)
    Qstar = q_backup(g, optimal_values(g))
    live = ~g.terminal
    assert np.abs(out["Q"][:, live] - Qstar[live]).max() < 1e-3
    # Terminal states never get a nonzero value.
    assert np.all(out["Q"][:, g.terminal] == 0.0)


def test_expected_sarsa_is_best_online_on_the_cliff():
    c = cliff_walking()
    e = run(c, "expected-sarsa", episodes=500, seeds=20)["returns"][:, -100:].mean()
    s = run(c, "sarsa", episodes=500, seeds=20)["returns"][:, -100:].mean()
    assert e > s


def test_band_is_a_confidence_interval():
    x = np.random.default_rng(0).normal(5.0, 1.0, size=(400, 50))
    b = band(x, window=5)
    assert np.all(b["lo"] < 5.0 + 0.2) and np.all(b["hi"] > 5.0 - 0.2)
    assert np.all(b["hi"] - b["lo"] < 0.2)


def test_visits_and_falls_are_recorded():
    c = cliff_walking()
    out = run(c, "q-learning", episodes=200, seeds=5, visits_last=20)
    assert out["visits"].sum() > 0
    assert out["falls"][24:36].sum() > 0               # falls happen from the row above the cliff
