import numpy as np

from hyper import mobius as mb

rng = np.random.default_rng(0)


def rand_point(r=0.9):
    return np.sqrt(rng.uniform(0, r * r)) * np.exp(1j * rng.uniform(0, 2 * np.pi))


def rand_map():
    return mb.compose(mb.moving(rand_point()), mb.rotation(rng.uniform(0, 2 * np.pi)))


def test_group_laws():
    m1, m2 = rand_map(), rand_map()
    z = rand_point()
    assert abs(mb.apply(mb.compose(m1, m2), z) - mb.apply(m1, mb.apply(m2, z))) < 1e-12
    assert abs(mb.apply(mb.inverse(m1), mb.apply(m1, z)) - z) < 1e-12
    assert abs(mb.det(mb.compose(m1, m2)) - 1) < 1e-12
    assert abs(mb.origin_image(mb.moving(z)) - z) < 1e-12
    assert abs(mb.apply(mb.translation(1.3, 0.4), 0) - np.tanh(0.65) * np.exp(0.4j)) < 1e-12


def test_isometries_keep_distance_and_angles():
    m = rand_map()
    z, w, u = rand_point(), rand_point(), rand_point()
    assert abs(mb.distance(z, w) - mb.distance(mb.apply(m, z), mb.apply(m, w))) < 1e-9
    assert abs(mb.angle_at(z, w, u) - mb.angle_at(*(mb.apply(m, x) for x in (z, w, u)))) < 1e-9
    # distance from the matrix agrees with distance from the point
    assert abs(mb.distance_from_origin(m) - mb.distance(0, mb.origin_image(m))) < 1e-9


def test_hyperboloid_from_matrix():
    m = rand_map()
    z = mb.origin_image(m)
    x, y, t = mb.hyperboloid(m)
    assert abs(t - (1 + abs(z) ** 2) / (1 - abs(z) ** 2)) < 1e-9
    assert abs(complex(x, y) - 2 * z / (1 - abs(z) ** 2)) < 1e-9
    assert abs(t * t - x * x - y * y - 1) < 1e-8


def test_geodesics():
    z1, z2 = rand_point(), rand_point()
    c, r = mb.geodesic_circle(z1, z2)
    assert abs(abs(z1 - c) - r) < 1e-9 and abs(abs(z2 - c) - r) < 1e-9
    assert abs(abs(c) ** 2 - r * r - 1) < 1e-9  # meets the unit circle at right angles
    pts = mb.geodesic_points(z1, z2, 50)
    assert np.allclose(np.abs(pts - c), r)
    # a geodesic is the shortest path: its pieces add up exactly
    assert abs(mb.distance(pts[:-1], pts[1:]).sum() - mb.distance(z1, z2)) < 1e-9
    assert mb.geodesic_circle(0.3, -0.5) is None


def test_models():
    z = rand_point()
    assert abs(mb.from_klein(mb.to_klein(z)) - z) < 1e-12
    assert mb.to_halfplane(z).imag > 0
    assert abs(mb.to_halfplane(0) - 1j) < 1e-15


def test_gauss_bonnet():
    """pi minus the angle sum equals the area found by integrating the area element."""
    from hyper.analysis import heptagon_area, random_triangles
    tri = random_triangles(80, np.random.default_rng(1))
    assert np.abs(tri[:, 0] - tri[:, 1]).max() < 1e-10
    area, exact = heptagon_area()
    assert abs(area - np.pi / 3) < 1e-12 and abs(exact - np.pi / 3) < 1e-15
