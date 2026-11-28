"""Two spam filters: multinomial Naive Bayes and logistic regression.

Naive Bayes. Treat a message as a bag of tokens drawn independently from a class-specific distribution θ_c.
Bayes' rule gives

    log P(spam | x) − log P(ham | x) = log π_spam/π_ham + Σ_w x_w (log θ_spam,w − log θ_ham,w)

Everything stays in log space: a product of hundreds of probabilities near 10⁻⁴ underflows a double long before
the end of a long message. Laplace (add-α) smoothing, θ_c,w = (n_c,w + α) / (n_c + α V), keeps a word never seen
in spam from making a message's spam probability exactly zero.

Logistic regression. P(spam | x) = σ(wᵀx + b). Minimise the average log loss plus (λ/2)‖w‖² by gradient descent
with Nesterov momentum. The loss is convex and, with λ > 0, strongly convex, so there is one minimum and the
step size can come from its smoothness constant: L = ‖X‖²/(4n) + λ, where ‖X‖ (the largest singular value) is
found by power iteration. Features are log(1 + count), scaled so every message vector has unit length.

Both expose per-token contributions to the log odds, which is what the page shows next to a message.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .sparse import Coo
from .text import sms_tokens


# ---------------------------------------------------------------- features


@dataclass
class Vocab:
    terms: list
    index: dict = field(default_factory=dict)

    def __post_init__(self):
        self.index = {t: i for i, t in enumerate(self.terms)}


def build_vocab(token_lists: list[list[str]], min_df: int = 1) -> Vocab:
    df = Counter(t for toks in token_lists for t in set(toks))
    return Vocab(sorted(t for t, c in df.items() if c >= min_df))


def counts(token_lists: list[list[str]], vocab: Vocab) -> Coo:
    rows, cols, vals = [], [], []
    for i, toks in enumerate(token_lists):
        for t, c in Counter(toks).items():
            j = vocab.index.get(t)
            if j is not None:
                rows.append(i)
                cols.append(j)
                vals.append(c)
    return Coo(np.array(rows, np.int64), np.array(cols, np.int64), np.array(vals, float),
               (len(token_lists), len(vocab.terms)))


def lr_features(X: Coo) -> Coo:
    """log(1 + count), each row scaled to unit length."""
    v = np.log1p(X.val)
    norm = np.sqrt(np.bincount(X.row, v * v, minlength=X.shape[0]))
    norm[norm == 0] = 1.0
    return Coo(X.row, X.col, v / norm[X.row], X.shape)


# ---------------------------------------------------------------- Naive Bayes


@dataclass
class NaiveBayes:
    log_prior: np.ndarray   # (2,) log π_ham, log π_spam
    log_theta: np.ndarray   # (2, V)

    @property
    def weights(self) -> np.ndarray:
        """Per-token log likelihood ratio log θ_spam,w − log θ_ham,w."""
        return self.log_theta[1] - self.log_theta[0]

    @property
    def bias(self) -> float:
        return float(self.log_prior[1] - self.log_prior[0])

    def log_odds(self, X: Coo) -> np.ndarray:
        return self.bias + X.matvec(self.weights)

    def proba(self, X: Coo) -> np.ndarray:
        return _sigmoid(self.log_odds(X))


def fit_nb(X: Coo, y: np.ndarray, alpha: float = 1.0) -> NaiveBayes:
    y = np.asarray(y)
    V = X.shape[1]
    log_theta = np.zeros((2, V))
    for c in (0, 1):
        n = np.bincount(X.col, X.val * (y[X.row] == c), minlength=V)
        log_theta[c] = np.log(n + alpha) - np.log(n.sum() + alpha * V)
    prior = np.array([(y == 0).mean(), (y == 1).mean()])
    return NaiveBayes(np.log(prior), log_theta)


# ---------------------------------------------------------------- logistic regression


@dataclass
class Logistic:
    w: np.ndarray
    b: float
    history: list = field(default_factory=list)   # (iteration, objective, gradient norm)

    @property
    def weights(self) -> np.ndarray:
        return self.w

    @property
    def bias(self) -> float:
        return self.b

    def log_odds(self, X: Coo) -> np.ndarray:
        return X.matvec(self.w) + self.b

    def proba(self, X: Coo) -> np.ndarray:
        return _sigmoid(self.log_odds(X))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def log_loss_terms(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """−[y log σ(z) + (1 − y) log(1 − σ(z))] = log(1 + e^z) − y z, computed without overflow."""
    return np.logaddexp(0.0, z) - y * z


def objective(X: Coo, y: np.ndarray, w: np.ndarray, b: float, lam: float):
    """Average log loss + (λ/2)‖w‖² and its gradient (the bias is not penalised)."""
    n = X.shape[0]
    z = X.matvec(w) + b
    f = log_loss_terms(z, y).mean() + 0.5 * lam * w @ w
    r = (_sigmoid(z) - y) / n
    return f, X.rmatvec(r) + lam * w, r.sum()


def spectral_norm(X: Coo, iters: int = 100, seed: int = 0) -> float:
    """Largest singular value of [X 1] by power iteration on its Gram matrix."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(X.shape[1] + 1)
    s = 0.0
    for _ in range(iters):
        u = X.matvec(v[:-1]) + v[-1]
        v_new = np.r_[X.rmatvec(u), u.sum()]
        s_new = np.sqrt(np.linalg.norm(v_new))
        v = v_new / np.linalg.norm(v_new)
        if abs(s_new - s) < 1e-10 * s_new:
            break
        s = s_new
    return s_new


def fit_logistic(X: Coo, y: np.ndarray, lam: float = 1e-4, tol: float = 1e-7, max_iter: int = 20000) -> Logistic:
    """Nesterov accelerated gradient with the constant-momentum schedule for strongly convex objectives,
    restarting the momentum whenever the objective goes up (O'Donoghue and Candès 2015)."""
    y = np.asarray(y, float)
    n, V = X.shape
    L = spectral_norm(X) ** 2 / (4 * n) + lam
    mu = lam
    beta = (np.sqrt(L) - np.sqrt(mu)) / (np.sqrt(L) + np.sqrt(mu))
    w, b = np.zeros(V), float(np.log(y.mean() / (1 - y.mean())))
    wv, bv = w.copy(), b
    f_prev = np.inf
    hist = []
    for k in range(max_iter):
        f, gw, gb = objective(X, y, wv, bv, lam)
        w_new, b_new = wv - gw / L, bv - gb / L
        f_new = objective(X, y, w_new, b_new, lam)[0]
        gnorm = np.sqrt(gw @ gw + gb * gb)
        if k % 10 == 0:
            hist.append((k, float(f_new), float(gnorm)))
        if gnorm < tol:
            w, b = w_new, b_new
            break
        if f_new > f_prev:          # restart: drop the momentum
            wv, bv = w.copy(), b
            f_prev = np.inf
            continue
        wv, bv = w_new + beta * (w_new - w), b_new + beta * (b_new - b)
        w, b, f_prev = w_new, b_new, f_new
    hist.append((k, float(objective(X, y, w, b, lam)[0]), float(gnorm)))
    return Logistic(w, b, hist)


# ---------------------------------------------------------------- explaining one message


def contributions(model, tokens: list[str], vocab: Vocab, transform=None) -> list[tuple[str, float]]:
    """How much each distinct token adds to the log odds of spam, largest effect first."""
    X = counts([tokens], vocab)
    if transform is not None:
        X = transform(X)
    w = model.weights
    out = [(vocab.terms[j], float(v * w[j])) for j, v in zip(X.col, X.val)]
    return sorted(out, key=lambda t: -abs(t[1]))


def tokenize_all(messages: list[str]) -> list[list[str]]:
    return [sms_tokens(m) for m in messages]
