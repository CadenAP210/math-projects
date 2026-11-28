import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from sift import classify as C
from sift import data


@pytest.fixture(scope="module")
def sms():
    msgs, y = data.sms()
    y = np.array(y)
    rng = np.random.default_rng(0)
    keep = np.sort(rng.choice(len(y), 1500, replace=False))
    toks = C.tokenize_all([msgs[i] for i in keep])
    voc = C.build_vocab(toks, min_df=2)
    return C.counts(toks, voc), y[keep], voc, toks


def test_naive_bayes_matches_sklearn(sms):
    X, y, _, _ = sms
    for alpha in (1.0, 0.1):
        nb = C.fit_nb(X, y, alpha)
        sk = MultinomialNB(alpha=alpha).fit(X.dense(), y)
        lp = sk.predict_log_proba(X.dense())
        assert np.allclose(nb.log_odds(X), lp[:, 1] - lp[:, 0], atol=1e-10)


def test_naive_bayes_survives_long_messages(sms):
    X, y, voc, _ = sms
    nb = C.fit_nb(X, y)
    long = C.counts([[voc.terms[0]] * 5000], voc)
    p = nb.proba(long)
    assert np.isfinite(nb.log_odds(long)).all() and 0 <= p[0] <= 1


def test_logistic_gradient_matches_autodiff(sms):
    from autodiff import Tensor, grad
    X, y, _, _ = sms
    F = C.lr_features(X)
    rows = np.arange(200)
    sub = F.rows(rows)
    Xd, yd = sub.dense(), y[rows].astype(float)
    rng = np.random.default_rng(3)
    w0, b0, lam = rng.standard_normal(Xd.shape[1]) * 0.3, 0.2, 1e-3
    f, gw, gb = C.objective(sub, yd, w0, b0, lam)
    w, b = Tensor(w0[:, None], requires_grad=True), Tensor(np.array([[b0]]), requires_grad=True)
    z = Tensor(Xd) @ w + b
    # log(1 + e^z) − y z, written as a stable softplus: max(z, 0) + log(1 + e^−|z|)
    softplus = z.relu() + ((-(z * z) ** 0.5).exp() + 1.0).log()
    loss = (softplus - Tensor(yd[:, None]) * z).mean() + 0.5 * lam * (w * w).sum()
    gw_ad, gb_ad = grad(loss, [w, b])
    assert loss.item() == pytest.approx(f, rel=1e-12)
    assert np.allclose(gw_ad.data[:, 0], gw, atol=1e-12) and gb_ad.item() == pytest.approx(gb, abs=1e-12)


def test_logistic_reaches_sklearn_optimum(sms):
    X, y, _, _ = sms
    F = C.lr_features(X)
    lam = 1e-3
    lr = C.fit_logistic(F, y, lam=lam, tol=1e-11)
    sk = LogisticRegression(C=1 / (lam * len(y)), tol=1e-12, max_iter=10000).fit(F.dense(), y)
    f_me, gw_me, gb_me = C.objective(F, y.astype(float), lr.w, lr.b, lam)
    f_sk, gw_sk, gb_sk = C.objective(F, y.astype(float), sk.coef_[0], sk.intercept_[0], lam)
    g_me, g_sk = np.hypot(np.linalg.norm(gw_me), gb_me), np.hypot(np.linalg.norm(gw_sk), gb_sk)
    assert f_me <= f_sk + 1e-14 and g_me < 1e-10
    # λ-strong convexity in w: ‖w − w*‖ ≤ ‖∇f(w)‖ / λ, so sklearn's answer is within its own gradient's bound
    assert np.linalg.norm(sk.coef_[0] - lr.w) <= (g_sk + g_me) / lam


def test_contributions_add_up_to_log_odds(sms):
    X, y, voc, toks = sms
    nb = C.fit_nb(X, y)
    lr = C.fit_logistic(C.lr_features(X), y, lam=1e-3, tol=1e-6)
    for i in (0, 5, 17):
        c_nb = C.contributions(nb, toks[i], voc)
        assert nb.bias + sum(v for _, v in c_nb) == pytest.approx(nb.log_odds(C.counts([toks[i]], voc))[0])
        c_lr = C.contributions(lr, toks[i], voc, C.lr_features)
        assert lr.bias + sum(v for _, v in c_lr) == pytest.approx(lr.log_odds(C.lr_features(C.counts([toks[i]], voc)))[0])


def test_spectral_norm_matches_numpy(sms):
    X, _, _, _ = sms
    F = C.lr_features(X)
    D = np.c_[F.dense(), np.ones(F.shape[0])]
    assert C.spectral_norm(F, iters=500) == pytest.approx(np.linalg.norm(D, 2), rel=1e-8)
