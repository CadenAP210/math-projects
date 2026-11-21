"""Random-walk Metropolis, Hamiltonian Monte Carlo, and the No-U-Turn sampler.

All three are Metropolis–Hastings chains that leave π(q) ∝ e^{−U(q)} invariant; they differ in how they
propose. Random-walk Metropolis takes a small Gaussian step in any direction. HMC adds a momentum p ~ N(0, M),
runs Hamilton's equations for the energy H = U + ½pᵀM⁻¹p with leapfrog, and accepts with min(1, e^{−ΔH}). The
trajectory follows the shape of the distribution, so it can move far and still be accepted. NUTS chooses
the trajectory length itself, extending in both directions until the path starts to turn back.

Each sampler returns a Chain. Counting gradient evaluations as well as seconds puts the samplers on an
even footing: one RWM step costs one evaluation of U, and one HMC step costs L gradients.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .adapt import DualAveraging, VarianceWindow, initial_step_size, windows
from .integrators import kinetic, leapfrog
from .targets import Target

DIVERGENCE = 1000.0  # an energy error this large means the integrator has blown up


@dataclass
class Chain:
    method: str
    draws: np.ndarray  # (n, d), after warmup
    accept: np.ndarray  # acceptance probability (HMC, NUTS: the mean over the trajectory) per draw
    step_size: float
    inv_mass: np.ndarray
    n_grad: np.ndarray  # gradient (or density) evaluations per draw
    divergent: np.ndarray  # bool per draw
    energy: np.ndarray  # H at the start of each transition
    depth: np.ndarray  # NUTS tree depth per draw (zeros otherwise)
    seconds: float  # sampling time, warmup excluded
    warmup_seconds: float
    warmup: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    trajectories: list = field(default_factory=list)  # with trace=True: each draw's trajectory, in time order

    @property
    def divergences(self) -> int:
        return int(self.divergent.sum())


def _start(target: Target, q0, rng):
    if q0 is not None:
        return np.array(q0, float)
    if target.initial is not None:
        return np.array(target.initial, float)
    return rng.uniform(-2, 2, target.dim)  # Stan's default initialisation


# ---------------------------------------------------------------------------- random-walk Metropolis

def rwm(target: Target, n_draws: int = 1000, n_warmup: int = 1000, q0=None, rng=None, scale: float | None = None,
        target_accept: float = 0.234) -> Chain:
    """Gaussian proposals q′ = q + s·√diag(Σ)·z. During warmup s is tuned towards 23.4% acceptance, the optimum
    for high-dimensional targets (Roberts, Gelman and Gilks 1997), and Σ to the variances seen, so it gets
    the same per-coordinate scaling the HMC mass matrix gets."""
    rng = rng or np.random.default_rng()
    d = target.dim
    q = _start(target, q0, rng)
    U = target.potential(q)
    log_s = math.log(scale if scale is not None else 2.38 / math.sqrt(d))
    sd = np.ones(d)
    since = 0
    window = VarianceWindow(d)
    ends = set(windows(n_warmup))
    warm = np.empty((n_warmup, d))
    out = np.empty((n_draws, d))
    accept = np.empty(n_draws)
    t0 = time.perf_counter()
    for i in range(n_warmup + n_draws):
        if i == n_warmup:
            t_warm = time.perf_counter() - t0
            t0 = time.perf_counter()
        prop = q + math.exp(log_s) * sd * rng.standard_normal(d)
        U1 = target.potential(prop)
        a = math.exp(min(0.0, U - U1)) if np.isfinite(U1) else 0.0
        if rng.random() < a:
            q, U = prop, U1
        if i < n_warmup:
            log_s += (a - target_accept) / (i + 1 - since) ** 0.6  # Robbins–Monro
            window.add(q)
            if i + 1 in ends:
                sd = np.sqrt(window.inv_mass())
                window.reset()
                since = i + 1  # new scaling, so restart the scale search with full gain
            warm[i] = q
        else:
            out[i - n_warmup] = q
            accept[i - n_warmup] = a
    secs = time.perf_counter() - t0
    if n_warmup == 0:
        t_warm = 0.0
    z = np.zeros(n_draws)
    return Chain("Random-walk Metropolis", out, accept, math.exp(log_s), sd**2, np.ones(n_draws, int),
                 z.astype(bool), z, z.astype(int), secs, t_warm, warm)


# ---------------------------------------------------------------------------- shared warmup for HMC and NUTS

def _hamiltonian(target, transition, name, n_draws, n_warmup, q0, rng, step_size, target_accept, adapt_mass,
                 jitter, inv_mass=None, trace=False):
    rng = rng or np.random.default_rng()
    d = target.dim
    pg = target.potential_and_grad
    q = _start(target, q0, rng)
    U, g = pg(q)
    inv_mass = np.ones(d) if inv_mass is None else np.array(inv_mass, float)
    eps = step_size or initial_step_size(q, U, g, pg, inv_mass, rng)
    adapt_eps = step_size is None and n_warmup > 0
    da = DualAveraging(eps, target_accept)
    window = VarianceWindow(d)
    ends = set(windows(n_warmup)) if adapt_mass else set()
    warm = np.empty((n_warmup, d))
    out = np.empty((n_draws, d))
    acc = np.empty(n_draws)
    grads = np.empty(n_draws, int)
    div = np.zeros(n_draws, bool)
    energy = np.empty(n_draws)
    depth = np.zeros(n_draws, int)
    paths = []
    t0 = time.perf_counter()
    t_warm = 0.0
    for i in range(n_warmup + n_draws):
        if i == n_warmup:
            if adapt_eps:
                eps = da.final
            t_warm = time.perf_counter() - t0
            t0 = time.perf_counter()
        sampling = i >= n_warmup
        e = eps * rng.uniform(1 - jitter, 1 + jitter) if (sampling and jitter) else eps
        p = rng.standard_normal(d) / np.sqrt(inv_mass)  # p ~ N(0, M), M = diag(1/inv_mass)
        H0 = U + kinetic(p, inv_mass)
        rec = [] if (trace and sampling) else None
        q, U, g, a, n_grad, diverged, tree_depth = transition(q, p, U, g, H0, e, inv_mass, rng, rec)
        if not sampling:
            if adapt_eps:
                eps = da.update(a)
            window.add(q)
            if i + 1 in ends:
                inv_mass = window.inv_mass()
                window.reset()
                if adapt_eps:  # a new metric needs a new step size
                    eps = initial_step_size(q, U, g, pg, inv_mass, rng, eps)
                    da.restart(eps)
            warm[i] = q
        else:
            j = i - n_warmup
            out[j], acc[j], grads[j], div[j], energy[j], depth[j] = q, a, n_grad, diverged, H0, tree_depth
            if rec is not None:
                paths.append(rec[0] if rec else None)
    return Chain(name, out, acc, eps, inv_mass, grads, div, energy, depth, time.perf_counter() - t0, t_warm, warm,
                 paths)


# ---------------------------------------------------------------------------- static HMC

def hmc(target: Target, n_draws: int = 1000, n_warmup: int = 1000, n_steps: int = 20, q0=None, rng=None,
        step_size: float | None = None, target_accept: float = 0.8, adapt_mass: bool = True,
        jitter: float = 0.1, inv_mass=None, trace: bool = False) -> Chain:
    """HMC with a fixed number of leapfrog steps L. After warmup the step size is jittered by ±10% so the
    trajectory length never locks onto a period of the target (Neal 2011, §5.4.2.2)."""

    def transition(q, p, U, g, H0, eps, inv_mass, rng, rec):
        if rec is None:
            q1, p1, U1, g1 = leapfrog(q, p, g, eps, n_steps, target.potential_and_grad, inv_mass)
        else:
            q1, p1, U1, g1, qs, _ = leapfrog(q, p, g, eps, n_steps, target.potential_and_grad, inv_mass, True)
            rec.append(qs)
        p1 = -p1  # makes the proposal its own inverse; with a symmetric K it doesn't change H
        H1 = U1 + kinetic(p1, inv_mass)
        dH = H1 - H0 if np.isfinite(H1) else np.inf
        a = math.exp(min(0.0, -dH)) if np.isfinite(dH) else 0.0
        diverged = not dH < DIVERGENCE
        if rng.random() < a:
            return q1, U1, g1, a, n_steps, diverged, 0
        return q, U, g, a, n_steps, diverged, 0

    return _hamiltonian(target, transition, f"HMC, L = {n_steps}", n_draws, n_warmup, q0, rng, step_size,
                        target_accept, adapt_mass, jitter, inv_mass, trace)


# ---------------------------------------------------------------------------- NUTS

@dataclass
class _Tree:
    """A stretch of trajectory, stored by its two ends in time order (minus = earliest)."""
    q_minus: np.ndarray
    p_minus: np.ndarray
    g_minus: np.ndarray
    q_plus: np.ndarray
    p_plus: np.ndarray
    g_plus: np.ndarray
    rho: np.ndarray  # sum of the momenta of every state in the tree
    log_w: float  # log Σ e^{−H} over the tree's states, relative to e^{−H0}
    q_prop: np.ndarray  # the state this tree would hand back, chosen with probability ∝ e^{−H}
    U_prop: float
    g_prop: np.ndarray
    n: int  # leapfrog steps taken
    accept_sum: float  # Σ min(1, e^{H0−H}), for dual averaging
    valid: bool = True  # no divergence and no U-turn inside
    divergent: bool = False


def _no_uturn(p_sharp_minus, p_sharp_plus, rho) -> bool:
    """The generalised criterion (Betancourt 2017): both ends still move along the summed momentum."""
    return float(p_sharp_minus @ rho) > 0 and float(p_sharp_plus @ rho) > 0


def _merge(left: _Tree, right: _Tree, take_right: bool, inv_mass) -> _Tree:
    """Join two adjacent trees (left earlier in time), keeping one proposal."""
    rho = left.rho + right.rho
    valid = left.valid and right.valid
    if valid:
        valid = (_no_uturn(inv_mass * left.p_minus, inv_mass * right.p_plus, rho)
                 # Stan's extra checks across the join, which catch U-turns that span the two halves
                 and _no_uturn(inv_mass * left.p_minus, inv_mass * right.p_minus, left.rho + right.p_minus)
                 and _no_uturn(inv_mass * left.p_plus, inv_mass * right.p_plus, right.rho + left.p_plus))
    prop = right if take_right else left
    return _Tree(left.q_minus, left.p_minus, left.g_minus, right.q_plus, right.p_plus, right.g_plus, rho,
                 float(np.logaddexp(left.log_w, right.log_w)), prop.q_prop, prop.U_prop, prop.g_prop,
                 left.n + right.n, left.accept_sum + right.accept_sum, valid, left.divergent or right.divergent)


def _build(q, p, g, direction, depth, eps, H0, pg, inv_mass, rng, rec=None) -> _Tree:
    """2^depth leapfrog steps from (q, p) in the given direction (±1). rec, if given, collects
    (direction, position) for every step, for drawing."""
    if depth == 0:
        q1, p1, U1, g1 = leapfrog(q, p, g, direction * eps, 1, pg, inv_mass)
        if rec is not None:
            rec.append((direction, q1))
        H1 = U1 + kinetic(p1, inv_mass) if np.isfinite(U1) else np.inf
        dH = H1 - H0 if np.isfinite(H1) else np.inf
        divergent = not dH < DIVERGENCE
        return _Tree(q1, p1, g1, q1, p1, g1, p1.copy(), -dH if np.isfinite(dH) else -np.inf, q1, U1, g1, 1,
                     math.exp(min(0.0, -dH)) if np.isfinite(dH) else 0.0, not divergent, divergent)
    first = _build(q, p, g, direction, depth - 1, eps, H0, pg, inv_mass, rng, rec)
    if not first.valid:
        return first
    if direction > 0:
        second = _build(first.q_plus, first.p_plus, first.g_plus, direction, depth - 1, eps, H0, pg, inv_mass, rng,
                        rec)
    else:
        second = _build(first.q_minus, first.p_minus, first.g_minus, direction, depth - 1, eps, H0, pg, inv_mass, rng,
                        rec)
    if not second.valid:
        first.valid = False
        first.divergent = first.divergent or second.divergent
        first.n += second.n
        first.accept_sum += second.accept_sum
        return first
    # Inside a subtree the proposal is drawn uniformly-progressively: the later half wins with its share
    # of the weight.
    total = np.logaddexp(first.log_w, second.log_w)
    take_second = rng.random() < math.exp(second.log_w - total)
    left, right = (first, second) if direction > 0 else (second, first)
    return _merge(left, right, take_second == (direction > 0), inv_mass)


def nuts(target: Target, n_draws: int = 1000, n_warmup: int = 1000, q0=None, rng=None,
         step_size: float | None = None, target_accept: float = 0.8, adapt_mass: bool = True,
         max_depth: int = 10, inv_mass=None, trace: bool = False) -> Chain:
    """The No-U-Turn sampler (Hoffman and Gelman 2014) in the form Stan uses: the trajectory doubles in a
    random direction each round; the next state is drawn from all of its states with probability ∝ e^{−H}
    (multinomial sampling, Betancourt 2017), biased towards the newest half; it stops when the ends of
    the trajectory, or of any subtree, start to turn back towards each other."""
    pg = target.potential_and_grad

    def transition(q, p, U, g, H0, eps, inv_mass, rng, rec):
        steps = [] if rec is not None else None
        tree = _Tree(q, p, g, q, p, g, p.copy(), 0.0, q, U, g, 0, 0.0)
        depth = 0
        while depth < max_depth:
            direction = 1 if rng.random() < 0.5 else -1
            if direction > 0:
                new = _build(tree.q_plus, tree.p_plus, tree.g_plus, 1, depth, eps, H0, pg, inv_mass, rng, steps)
            else:
                new = _build(tree.q_minus, tree.p_minus, tree.g_minus, -1, depth, eps, H0, pg, inv_mass, rng, steps)
            depth += 1
            if not new.valid:
                tree.n += new.n
                tree.accept_sum += new.accept_sum
                tree.divergent = tree.divergent or new.divergent
                break
            # Biased progressive sampling: move to the new half with probability min(1, w_new / w_old),
            # which favours states far from the start.
            take_new = rng.random() < math.exp(min(0.0, new.log_w - tree.log_w))
            left, right = (tree, new) if direction > 0 else (new, tree)
            tree = _merge(left, right, take_new == (direction > 0), inv_mass)
            if not tree.valid:
                break
        a = tree.accept_sum / max(tree.n, 1)
        if rec is not None:  # the orbit in time order: backward steps reversed, the start, forward steps
            back = [x for d, x in steps if d < 0][::-1]
            rec.append(np.array(back + [q] + [x for d, x in steps if d > 0]))
        return tree.q_prop, tree.U_prop, tree.g_prop, a, tree.n, tree.divergent, depth

    return _hamiltonian(target, transition, "NUTS", n_draws, n_warmup, q0, rng, step_size, target_accept,
                        adapt_mass, 0.0, inv_mass, trace)


def sample(target: Target, method: str, **kwargs) -> Chain:
    return {"rwm": rwm, "hmc": hmc, "nuts": nuts}[method](target, **kwargs)
