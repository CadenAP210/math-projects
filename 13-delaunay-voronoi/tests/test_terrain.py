import numpy as np

from geom.terrain import GreedyMesh, grid_mesh, load_terrain


def test_greedy_mesh_beats_a_grid_and_interpolates_its_vertices():
    z, metres = load_terrain()
    assert z.shape == (256, 256) and 20 < metres < 30 and 2400 < z.max() < 2560
    g = GreedyMesh(z).run(400)
    assert g.dt.check() == [] and g.dt.locally_delaunay()
    surf = g.surface()
    xs, ys = np.array(g.dt.x, int), np.array(g.dt.y, int)
    assert np.allclose(surf[ys, xs], z[ys, xs])
    assert not np.isnan(surf).any()
    assert g.rms_error() < 0.75 * grid_mesh(z, 400).rms_error()


def test_max_error_is_the_heap_top():
    z = load_terrain()[0][:64, :64]
    g = GreedyMesh(z).run(60)
    assert np.isclose(g.max_error(), np.abs(g.surface() - z).max())


def test_exact_on_a_plane():
    y, x = np.mgrid[0:32, 0:32]
    g = GreedyMesh(3 * x - 2 * y + 7.0)
    assert not g.step() and g.vertices == 4
