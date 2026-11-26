import numpy as np
from scipy.spatial import Voronoi as ScipyVoronoi

from geom.delaunay import Delaunay
from geom.voronoi import cells, circumcenters, nearest_site_image, polygon_area_centroid, voronoi_edges

BOX = (0.0, 0.0, 1.0, 1.0)


def test_circumcentres_are_equidistant_and_match_scipy():
    rng = np.random.default_rng(0)
    p = rng.random((400, 2))
    dt = Delaunay(p)
    cc = circumcenters(p, dt.triangles)
    d = np.linalg.norm(p[dt.triangles] - cc[:, None, :], axis=2)
    assert np.allclose(d, d[:, :1], rtol=1e-9)
    ref = ScipyVoronoi(p).vertices
    assert len(cc) == len(ref)
    a = np.array(sorted(map(tuple, np.round(cc, 8))))
    b = np.array(sorted(map(tuple, np.round(ref, 8))))
    assert np.allclose(a, b)


def test_every_voronoi_vertex_has_no_site_closer_than_its_three():
    rng = np.random.default_rng(1)
    p = rng.random((200, 2))
    dt = Delaunay(p)
    cc = circumcenters(p, dt.triangles)
    r = np.linalg.norm(p[dt.triangles[:, 0]] - cc, axis=1)
    dmin = np.linalg.norm(p[None, :, :] - cc[:, None, :], axis=2).min(1)
    assert np.all(dmin >= r * (1 - 1e-9))


def test_edge_and_ray_counts():
    rng = np.random.default_rng(2)
    p = rng.random((300, 2))
    dt = Delaunay(p)
    seg, rays, _ = voronoi_edges(dt)
    assert len(seg) + len(rays) == len(dt.edges())  # one Voronoi edge per Delaunay edge
    assert len(rays) == len(dt.hull())


def test_cells_tile_the_box_and_hold_their_nearest_pixels():
    rng = np.random.default_rng(3)
    p = rng.random((150, 2))
    dt = Delaunay(p)
    cs = cells(dt, BOX)
    areas = [polygon_area_centroid(c)[0] for c in cs]
    assert abs(sum(areas) - 1) < 1e-12 and min(areas) > 0
    lab = nearest_site_image(p, (96, 96), BOX)
    xs = (np.arange(96) + 0.5) / 96
    X, Y = np.meshgrid(xs, xs)
    for i, poly in enumerate(cs):
        m = len(poly)
        inside = np.ones(X.shape, bool)
        for k in range(m):
            a, b = poly[k], poly[(k + 1) % m]
            inside &= (b[0] - a[0]) * (Y - a[1]) - (b[1] - a[1]) * (X - a[0]) > 1e-12
        assert (lab[inside] == i).all()


def test_cells_for_collinear_and_duplicate_sites():
    p = np.array([[0.1, 0.5], [0.4, 0.5], [0.9, 0.5], [0.4, 0.5]])
    dt = Delaunay(p)
    cs = cells(dt, BOX)
    assert len(cs[3]) == 0
    areas = [polygon_area_centroid(c)[0] for c in cs[:3]]
    assert np.allclose(areas, [0.25, 0.4, 0.35])
