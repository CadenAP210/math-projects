import numpy as np

from geom import sampling as S


def test_lloyd_lowers_the_energy_every_step():
    rng = np.random.default_rng(0)
    _, energies = S.lloyd(S.white(300, rng), 12, record=True)
    assert all(b <= a + 1e-12 for a, b in zip(energies, energies[1:]))
    # The hexagonal optimum for n cells in a unit square is 5/(18√3)/n per cell area: within 10% after 12 steps.
    hex_energy = 5 / (18 * np.sqrt(3)) / 300
    assert energies[-1] < 1.1 * hex_energy


def test_blue_noise_beats_white_noise():
    rng = np.random.default_rng(1)
    w = S.white(400, rng)
    lloyd = S.lloyd(w, 30)
    disk = S.poisson_disk(400, rng)
    nw, nl, nd = (S.normalized_min_distance(p) for p in (w, lloyd, disk))
    assert nw < 0.2 and nl > 0.6 and nd >= 0.75 - 1e-9
    _, sw = S.radial_spectrum(w, 24)
    _, sl = S.radial_spectrum(lloyd, 24)
    assert sw[:5].mean() > 0.5 and sl[:5].mean() < 0.1  # low frequencies emptied out


def test_min_distance_uses_delaunay_edges_correctly():
    rng = np.random.default_rng(2)
    p = rng.random((500, 2))
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    np.fill_diagonal(d, np.inf)
    assert np.isclose(S.min_distance(p), d.min())


def test_weighted_lloyd_needs_a_start_drawn_from_the_density():
    rng = np.random.default_rng(3)
    density = np.ones((64, 64))
    density[:, 32:] = 9.0  # right half nine times denser
    # From white noise Lloyd reaches a fixed point with the sites still split evenly.
    stuck = S.lloyd(S.white(400, rng), 40, density=density)
    assert abs((stuck[:, 0] > 0.5).mean() - 0.5) < 0.05
    again, _, _ = S.lloyd_step(stuck, density=density)
    assert np.abs(again - stuck).max() < 1e-3
    # Drawn from the density first, the dense half keeps most of the sites and Lloyd evens out their spacing.
    start = S.from_density(density, 400, rng)
    assert (start[:, 0] > 0.5).mean() > 0.85
    p = S.lloyd(start, 30, density=density)
    assert (p[:, 0] > 0.5).mean() > 0.8
    assert S.min_distance(p[p[:, 0] > 0.55]) > 2 * S.min_distance(start[start[:, 0] > 0.55])
