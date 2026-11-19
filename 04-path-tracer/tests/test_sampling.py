import numpy as np
import pytest

from tracer.sampling import (
    TriangleLights,
    basis,
    cosine_hemisphere,
    fresnel_dielectric,
    power_heuristic,
    uniform_hemisphere,
)

rng = np.random.default_rng(3)
N = 200_000


def test_basis_is_orthonormal_and_right_handed():
    n = rng.normal(size=(1000, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n[0] = [0, 0, -1]  # the branch point of the construction
    t, b = basis(n)
    for x, y in ((t, b), (t, n), (b, n)):
        assert np.allclose(np.einsum("ij,ij->i", x, y), 0, atol=1e-12)
    assert np.allclose(np.cross(t, b), n)


@pytest.mark.parametrize("sampler", [uniform_hemisphere, cosine_hemisphere])
def test_both_samplers_integrate_cosine_to_pi(sampler):
    local, pdf = sampler(rng.random(N), rng.random(N))
    assert np.allclose(np.linalg.norm(local, axis=1), 1)
    assert np.all(local[:, 2] >= 0)
    estimate = np.mean(local[:, 2] / pdf)
    assert estimate == pytest.approx(np.pi, rel=0.01)


def test_cosine_sampling_has_zero_variance_for_the_cosine_integrand():
    local, pdf = cosine_hemisphere(rng.random(1000), rng.random(1000))
    assert np.allclose(local[:, 2] / pdf, np.pi)


def test_cosine_samples_have_the_right_distribution():
    local, _ = cosine_hemisphere(rng.random(N), rng.random(N))
    # Under pdf cos(theta)/pi, E[cos] = 2/3 and P(cos > 1/2) = 3/4.
    assert np.mean(local[:, 2]) == pytest.approx(2 / 3, abs=3e-3)
    assert np.mean(local[:, 2] > 0.5) == pytest.approx(0.75, abs=3e-3)


def solid_angle(p, a, b, c):
    """Van Oosterom and Strackee's closed form for the solid angle of a triangle seen from p."""
    a, b, c = a - p, b - p, c - p
    la, lb, lc = (np.linalg.norm(x) for x in (a, b, c))
    num = abs(a @ np.cross(b, c))
    den = la * lb * lc + (a @ b) * lc + (a @ c) * lb + (b @ c) * la
    return 2 * np.arctan2(num, den)


def test_light_sampling_pdf_converts_area_to_solid_angle_correctly():
    # Estimate the solid angle of two triangles as E[1 / pdf_omega] over area samples.
    v0 = np.array([[0.0, 2, 0], [1.0, 3, 1]])
    v1 = np.array([[1.0, 2, 0], [2.0, 3, 1]])
    v2 = np.array([[0.0, 2, 1], [1.0, 3, 2]])
    lights = TriangleLights(v0, v1, v2, np.ones((2, 3)), np.arange(2))
    p = np.array([0.3, 0.0, 0.2])
    points, normals, _, pdf_area = lights.sample(rng.random(N), rng.random(N), rng.random(N))
    to = points - p
    dist2 = np.einsum("ij,ij->i", to, to)
    cos_l = np.abs(np.einsum("ij,ij->i", normals, to)) / np.sqrt(dist2)
    pdf_omega = pdf_area * dist2 / cos_l
    exact = sum(solid_angle(p, v0[k], v1[k], v2[k]) for k in range(2))
    assert np.mean(1 / pdf_omega) == pytest.approx(exact, rel=0.01)


def test_light_points_are_uniform_over_area():
    v0, v1, v2 = np.array([[0.0, 0, 0]]), np.array([[3.0, 0, 0]]), np.array([[0.0, 1, 0]])
    lights = TriangleLights(v0, v1, v2, np.ones((1, 3)), np.arange(1))
    points, *_ = lights.sample(rng.random(N), rng.random(N), rng.random(N))
    assert np.allclose(points.mean(axis=0), [1.0, 1 / 3, 0], atol=5e-3)


def test_power_heuristic_weights_sum_to_one():
    a, b = rng.random(100) * 5, rng.random(100) * 5
    assert np.allclose(power_heuristic(a, b) + power_heuristic(b, a), 1)


def test_fresnel_limits():
    assert fresnel_dielectric(np.array([1.0]), 1.5)[0] == pytest.approx(0.04)
    assert fresnel_dielectric(np.array([1e-9]), 1.5)[0] == pytest.approx(1.0, abs=1e-6)
    # From inside glass (eta = 1/1.5) beyond the critical angle: total internal reflection.
    critical = np.sqrt(1 - (1 / 1.5) ** 2)
    assert fresnel_dielectric(np.array([critical * 0.99]), 1 / 1.5)[0] == 1.0
    # Reflectance is the same from either side at matching angles (Helmholtz reciprocity).
    cos_out = np.array([0.8])
    sin_in = np.sqrt(1 - 0.8**2) / 1.5
    cos_in = np.sqrt(1 - sin_in**2)
    assert fresnel_dielectric(cos_out, 1.5)[0] == pytest.approx(fresnel_dielectric(np.array([cos_in]), 1 / 1.5)[0])
