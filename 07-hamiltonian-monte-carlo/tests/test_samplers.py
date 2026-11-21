import numpy as np
import pytest

from hmc import adapt, credit, diagnostics as D, samplers as S, targets


def ks_p(a, b):
    stats = pytest.importorskip("scipy.stats")
    return stats.ks_2samp(a, b).pvalue


@pytest.mark.parametrize("method", ["rwm", "hmc", "nuts"])
@pytest.mark.parametrize("t", [targets.correlated_2d(0.95), targets.banana()], ids=lambda t: t.name)
def test_moments_match_the_exact_answer(method, t):
    n = 20_000 if method == "rwm" else 3000
    chains = [S.sample(t, method, n_draws=n, n_warmup=1000, rng=np.random.default_rng(k)) for k in range(4)]
    x = np.stack([c.draws for c in chains])
    exact = t.exact(400_000, np.random.default_rng(99))
    for j in range(t.dim):
        ess = D.ess(x[:, :, j], "mean")
        se = exact[:, j].std() / np.sqrt(ess)
        assert abs(x[:, :, j].mean() - exact[:, j].mean()) < 5 * se
        assert D.rhat(x[:, :, j]) < 1.02


@pytest.mark.parametrize("method", ["hmc", "nuts"])
def test_one_transition_from_the_target_stays_on_the_target(method):
    # Invariance, the defining property: start from exact draws, take one step, compare distributions.
    t = targets.banana()
    starts = t.exact(1500, np.random.default_rng(5))
    kw = {"n_steps": 10} if method == "hmc" else {}
    out = np.array([S.sample(t, method, n_draws=1, n_warmup=0, step_size=0.3, adapt_mass=False, q0=s,
                             rng=np.random.default_rng(i), **kw).draws[0] for i, s in enumerate(starts)])
    assert not np.allclose(out, starts)
    for j in range(2):
        assert ks_p(out[:, j], starts[:, j]) > 0.01


def test_hmc_beats_random_walk_per_second_in_100_dimensions():
    t = targets.scaled_gaussian(100)
    rw = S.rwm(t, n_draws=20_000, n_warmup=20_000, rng=np.random.default_rng(1))
    nu = S.nuts(t, n_draws=1000, n_warmup=1000, rng=np.random.default_rng(1))
    rate = lambda c: min(D.ess(c.draws[:, j]) for j in range(100)) / c.seconds
    assert rate(nu) > 3 * rate(rw)


def test_dual_averaging_reaches_the_target_acceptance():
    t = targets.scaled_gaussian(50)
    for goal in (0.65, 0.9):
        c = S.nuts(t, n_draws=1500, n_warmup=1000, target_accept=goal, rng=np.random.default_rng(2))
        assert abs(c.accept.mean() - goal) < 0.06


def test_mass_matrix_learns_the_variances():
    t = targets.scaled_gaussian(20)
    c = S.nuts(t, n_draws=200, n_warmup=1000, rng=np.random.default_rng(3))
    ratio = c.inv_mass / np.linspace(0.01, 1, 20) ** 2
    assert np.all((ratio > 0.6) & (ratio < 1.6))


def test_warmup_windows_follow_stan():
    assert adapt.windows(1000) == [100, 150, 250, 450, 950]
    assert adapt.windows(150) == [100]  # 75 + 25 + 50 fits exactly
    assert adapt.windows(100) == [90]  # too short: buffers shrink to 15% and 10%
    assert adapt.windows(10) == []


def test_nuts_stops_at_a_u_turn():
    # On a 1-D standard normal a trajectory U-turns after about half a period (π/ε steps), so the tree
    # depth must stay small even with a tiny step.
    c = S.nuts(targets.gaussian(np.eye(1)), n_draws=300, n_warmup=0, step_size=0.05, adapt_mass=False,
               rng=np.random.default_rng(4))
    assert c.depth.max() <= 8 and c.n_grad.mean() < 2 * np.pi / 0.05


def test_centred_funnel_misses_the_neck_and_the_diagnostics_notice():
    t = targets.funnel()
    chains = [S.nuts(t, n_draws=2000, n_warmup=1000, rng=np.random.default_rng(k)) for k in range(4)]
    v = np.stack([c.draws[:, 0] for c in chains])
    # The exact 1% quantile of v is −7.0 and its sd 3; the chains can't get down the neck.
    assert np.quantile(v, 0.01) > -6.0 and v.std() < 2.8
    # Not every chain diverges (a chain can be wrong without one), but together they do, and they disagree.
    assert sum(c.divergences for c in chains) > 0
    assert D.rhat(v) > 1.01


def test_noncentred_funnel_has_no_divergences_and_reaches_the_neck():
    c = S.nuts(targets.funnel_noncentered(), n_draws=2000, n_warmup=1000, rng=np.random.default_rng(6))
    v = targets.funnel_from_noncentered(c.draws)[:, 0]
    assert c.divergences == 0
    assert np.quantile(v, 0.01) < -6.0
    assert v.std() == pytest.approx(3.0, rel=0.1)


def test_credit_posterior_agrees_with_the_laplace_approximation():
    # With 1,000 observations the posterior is close to Gaussian, centred at the mode with covariance the
    # inverse Hessian. That approximation comes from Newton's method, independently of any sampler.
    X, y, _ = credit.load()
    t = credit.target("numpy")
    prior = 1 / np.r_[10.0, np.full(48, 2.5)] ** 2
    beta = np.zeros(49)
    for _ in range(30):
        _, g = t.potential_and_grad(beta)
        s = 1 / (1 + np.exp(-X @ beta))
        H = X.T @ (X * (s * (1 - s))[:, None]) + np.diag(prior)
        beta -= np.linalg.solve(H, g)
    sd = np.sqrt(np.diag(np.linalg.inv(H)))
    c = S.nuts(credit.target("autodiff"), n_draws=1000, n_warmup=600, rng=np.random.default_rng(7))
    assert c.divergences == 0
    z = (c.draws.mean(0) - beta) / sd
    # Means within half a posterior sd of the mode: rare categories (9 applicants for "retraining") have
    # skewed posteriors, so the mean and the mode differ by more than the Monte Carlo error (~0.04 sd).
    assert np.abs(z).max() < 0.5
    assert np.median(np.abs(z)) < 0.1
    np.testing.assert_allclose(c.draws.std(0) / sd, 1, atol=0.2)
