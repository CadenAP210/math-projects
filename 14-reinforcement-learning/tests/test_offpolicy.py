import numpy as np

from rl.offpolicy import GAMMA, baird, baird_features, refresh_map, spectral_radius, w_2w


def test_baird_features_represent_every_value_function():
    assert np.linalg.matrix_rank(baird_features()) == 7


def test_off_policy_td_diverges():
    r = baird(steps=20_000)
    assert np.all(r["error"][-1] > 1e6)
    r = baird(steps=20_000, expected=True)
    assert r["error"][-1, 0] > 1e6


def test_target_network_fixes_baird():
    r = baird(steps=100_000, target_every=100, record_every=10_000)
    assert np.all(r["error"][-1] < 1e-3)
    r = baird(steps=100_000, target_every=200, expected=True, record_every=10_000)
    assert r["error"][-1, 0] < 0.01


def test_refreshing_too_often_is_no_fix():
    r = baird(steps=100_000, target_every=50, record_every=10_000)
    assert np.median(r["error"][-1]) > 1e6


def test_refresh_map_explains_the_threshold():
    assert spectral_radius(refresh_map(0)) > 1
    assert spectral_radius(refresh_map(50)) > 1
    assert spectral_radius(refresh_map(100)) < 1
    # A long enough phase solves the inner fit exactly, leaving one Bellman step: rate γ.
    assert abs(spectral_radius(refresh_map(20_000)) - GAMMA) < 1e-6


def test_refresh_map_predicts_the_expected_iteration():
    K = 100
    M = refresh_map(K)
    r = baird(steps=K * 5, target_every=K, expected=True, record_every=K)
    X = baird_features()
    v = [w @ X.T for w in r["w"][:, 0]]
    for a, b in zip(v, v[1:]):
        assert np.allclose(M @ a, b, rtol=1e-8, atol=1e-8)


def test_target_network_cannot_fix_an_unrepresentable_target():
    assert abs(w_2w(steps=200)[-1]) > 1e4
    assert abs(w_2w(steps=200, target_every=20)[-1]) > 1e2
    assert abs(w_2w(steps=200, gamma=0.4)[-1]) < 0.05
