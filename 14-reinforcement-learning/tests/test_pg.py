import numpy as np

from rl import cartpole
from rl.nets import Net, Tensor
from rl.pg import Agent, evaluate, gae, gradient_samples, ppo, reinforce


def test_first_step_matches_the_equations_of_motion():
    s = np.zeros((1, 4))
    nxt = cartpole.dynamics(s, np.array([1]))
    temp = 10.0 / 1.1
    theta_acc = -temp / (0.5 * (4 / 3 - 0.1 / 1.1))
    x_acc = temp - 0.05 * theta_acc / 1.1
    assert np.allclose(nxt[0], [0.0, 0.02 * x_acc, 0.0, 0.02 * theta_acc])


def test_dynamics_are_mirror_symmetric():
    rng = np.random.default_rng(0)
    s = rng.normal(0, 0.1, size=(100, 4))
    a = rng.integers(0, 2, 100)
    assert np.allclose(cartpole.dynamics(-s, 1 - a), -cartpole.dynamics(s, a))


def test_small_angle_gain_matches_the_linearized_equation():
    # To first order in θ, θ̈ grows by g θ / (l (4/3 − m/M)) whatever the push: the inverted pendulum.
    eps = 1e-6
    gain = 9.8 / (0.5 * (4 / 3 - 0.1 / 1.1))
    for a in (0, 1):
        base = cartpole.dynamics(np.zeros((1, 4)), np.array([a]))[0, 3]
        tilted = cartpole.dynamics(np.array([[0.0, 0.0, eps, 0.0]]), np.array([a]))[0, 3]
        assert abs((tilted - base) / (0.02 * eps) - gain) < 1e-4 * gain


def test_termination_and_truncation():
    env = cartpole.CartPole(2, np.random.default_rng(0))
    env.state = np.array([[2.39, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    env.t[1] = cartpole.MAX_STEPS - 1
    _, r, term, trunc, final = env.step(np.array([1, 1]))
    assert list(term) == [True, False] and list(trunc) == [False, True]
    assert final[0, 0] > 2.4 and np.all(r == 1)
    assert env.t.tolist() == [0, 0]


def test_network_gradient_matches_finite_differences():
    rng = np.random.default_rng(3)
    net = Net([4, 8, 2], rng, out_scale=1.0)
    x = rng.normal(size=(5, 4))
    net.forward(x).tanh().sum().backward()
    W = net.layers[0][0]
    analytic = W.grad.data.copy()
    h = 1e-6
    numeric = np.zeros_like(analytic)
    for idx in np.ndindex(W.data.shape):
        W.data[idx] += h
        up = np.tanh(net.numpy_forward(x)).sum()
        W.data[idx] -= 2 * h
        down = np.tanh(net.numpy_forward(x)).sum()
        W.data[idx] += h
        numeric[idx] = (up - down) / (2 * h)
    assert np.allclose(analytic, numeric, atol=1e-7)


def test_ppo_clip_gradient_matches_the_clipped_objective():
    # The masked loss must have the same gradient as −mean(min(ρA, clip(ρ)A)), away from the kinks.
    rng = np.random.default_rng(4)
    agent = Agent(rng, hidden=8)
    X = rng.normal(size=(64, 4))
    A = rng.integers(0, 2, 64)
    adv = rng.normal(size=64)
    old = agent.log_probs(X, A).data + rng.normal(0, 0.3, 64)     # pretend an earlier policy
    eps = 0.2

    def objective():
        ratio = np.exp(agent.log_probs(X, A).data - old)
        return -np.mean(np.minimum(ratio * adv, np.clip(ratio, 1 - eps, 1 + eps) * adv))

    ratio = (agent.log_probs(X, A) - Tensor(old)).exp()
    r = ratio.data
    active = ~(((adv > 0) & (r > 1 + eps)) | ((adv < 0) & (r < 1 - eps)))
    assert 0 < active.sum() < 64
    for p in agent.policy.parameters():
        p.grad = None
    (-(ratio * Tensor(adv * active)).mean()).backward()
    W = agent.policy.layers[-1][0]
    h = 1e-6
    for idx in list(np.ndindex(W.data.shape))[:6]:
        W.data[idx] += h
        up = objective()
        W.data[idx] -= 2 * h
        down = objective()
        W.data[idx] += h
        assert abs((up - down) / (2 * h) - W.grad.data[idx]) < 1e-6


def test_gae_limits():
    rng = np.random.default_rng(5)
    T, n = 30, 3
    r = rng.normal(size=(T, n))
    v = rng.normal(size=(T, n))
    nv = rng.normal(size=(T, n))
    nv[:-1] = v[1:]
    term = np.zeros((T, n))
    end = np.zeros((T, n))
    term[10, 0] = end[10, 0] = 1
    end[20, 1] = 1                                       # truncation: ends but bootstraps
    td = r + 0.9 * nv * (1 - term) - v
    assert np.allclose(gae(r, v, nv, term, end, 0.9, 0.0), td)
    # λ = 1: the advantage is the discounted sum of rewards up to the episode end, plus the bootstrap there.
    A = gae(r, v, nv, term, end, 0.9, 1.0)
    G = np.zeros(n)
    for t in range(T - 1, -1, -1):
        G = r[t] + 0.9 * np.where(end[t] > 0, nv[t] * (1 - term[t]), G if t < T - 1 else nv[t])
        assert np.allclose(A[t], G - v[t])


def test_baseline_keeps_the_gradient_and_cuts_its_variance():
    agent = reinforce(seed=0, total_steps=15_000)["agent"]
    g = gradient_samples(agent, episodes=200)
    assert g["plain"]["variance"] > 1.3 * g["baseline"]["variance"]
    m1, m2 = g["plain"]["mean"], g["baseline"]["mean"]
    assert m1 @ m2 / np.linalg.norm(m1) / np.linalg.norm(m2) > 0.98


def test_reinforce_solves_cartpole():
    agent = reinforce(seed=1, total_steps=120_000)["agent"]
    assert evaluate(agent).mean() >= 475


def test_ppo_solves_cartpole():
    out = ppo(seed=1, total_steps=150_000)
    assert evaluate(out["agent"]).mean() >= 475
    assert 0 < np.mean(out["clip_fraction"]) < 0.5
