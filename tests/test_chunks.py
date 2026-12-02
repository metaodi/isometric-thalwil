"""Chunk grid, building ownership and building subsets (pipeline/chunks.py)."""

import numpy as np
from shapely.geometry import Polygon, box

from chunks import building_bboxes, chunk_grid, grid_origin, owner_names, subset_buildings


def test_chunk_grid_is_aligned_and_skips_cells_outside_the_area():
    tri = Polygon([(100, 100), (1400, 100), (100, 1400)])
    cells = chunk_grid(tri, 500)
    names = {c["name"] for c in cells}
    assert "0_0" in names and "1000_0" in names and "0_1000" in names
    assert "1000_1000" not in names  # in the bbox, outside the triangle
    assert all(c["core"][0] % 500 == 0 and c["core"][1] % 500 == 0 for c in cells)


def test_every_point_has_exactly_one_owner_on_cell_edges():
    xy = np.array([[0.0, 0.0], [499.999, 10.0], [500.0, 10.0], [-0.1, 999.9]])
    assert owner_names(xy, 500) == ["0_0", "0_0", "500_0", "-500_500"]


def test_grid_origin_is_snapped_to_chunk_size():
    cells = chunk_grid(box(2681267, 1241863, 2683767, 1245475), 500)
    assert grid_origin(cells, 500) == (2682500.0, 1243500.0)


def _two_buildings():
    # building 0: one triangle at x 0..1; building 1: two triangles at x 10..12
    verts = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [10, 0, 0], [12, 0, 0], [10, 2, 0], [12, 2, 0]], float
    )
    tris = np.array([[0, 1, 2], [3, 4, 5], [4, 6, 5]])
    cls = np.array([0, 0, 1], np.uint8)
    bid = np.array([0, 1, 1])
    meta = [("g0", "k", 5.0, "100"), ("g1", "k", 7.0, "")]
    return verts, tris, cls, bid, meta


def test_building_bboxes():
    verts, tris, _, bid, _ = _two_buildings()
    bb = building_bboxes(verts, tris, bid, 2)
    assert bb.tolist() == [[0, 0, 1, 1], [10, 0, 12, 2]]


def test_subset_buildings_reindexes_to_local_ids():
    v, t, c, b, m = subset_buildings(*_two_buildings(), keep_ids=np.array([1]))
    assert len(v) == 4 and t.max() == 3  # only the vertices of building 1, renumbered
    assert b.tolist() == [0, 0] and c.tolist() == [0, 1]
    assert [tuple(x) for x in m] == [("g1", "k", 7.0, "")]
    assert np.allclose(v[t[0]], [[10, 0, 0], [12, 0, 0], [10, 2, 0]])


def test_subset_without_buildings_keeps_meta_shape():
    *_, m = subset_buildings(*_two_buildings(), keep_ids=np.array([], int))
    assert m.shape == (0, 4)


def test_prune_chunk_removes_only_intermediates(tmp_path):
    from chunks import prune_chunk

    (tmp_path / "mesh_tex").mkdir()
    (tmp_path / "mesh_tex" / "00000.jpg").write_bytes(b"x" * 10)
    (tmp_path / "scene.blend1").write_bytes(b"x" * 5)
    (tmp_path / "ortho.png").write_bytes(b"x" * 7)
    for keep in ("scene.blend", "atlas.jpg", "scene_data.npz", "classes.png"):
        (tmp_path / keep).write_bytes(b"k")
    assert prune_chunk(tmp_path) == 22
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "atlas.jpg",
        "classes.png",
        "scene.blend",
        "scene_data.npz",
    ]
    assert prune_chunk(tmp_path) == 0


def test_built_chunks_skips_empty(tmp_path):
    from chunks import EMPTY_MARKER, built_chunks

    for n in ("a", "b"):
        (tmp_path / "chunks" / n).mkdir(parents=True)
    (tmp_path / "chunks" / "b" / EMPTY_MARKER).write_text("{}")
    got = built_chunks(tmp_path, [{"name": "a"}, {"name": "b"}])
    assert [c["name"] for c in got] == ["a"]
