"""Data selection (fetch.py, mesh_index.py) and model resolution (stylize.py)."""

import pytest
from shapely.geometry import Polygon

import fetch
import mesh_index
from stylize import resolve


def _item(id_, dt, assets):
    return {"id": id_, "properties": {"datetime": dt}, "assets": {k: {} for k in assets}}


def test_spatial_key_strips_year():
    assert fetch.spatial_key("swissimage-dop10_2025_2683-1248") == "swissimage-dop10_2683-1248"
    assert fetch.spatial_key("swissalti3d_2019_2683-1248") == "swissalti3d_2683-1248"


def test_select_keeps_newest_item_per_tile_and_matching_asset():
    items = [
        _item("dop_2021_1-1", "2021-06-01", ["a_0.1_2056.tif", "a_2_2056.tif"]),
        _item("dop_2025_1-1", "2025-03-01", ["a_0.1_2056.tif"]),
        _item("dop_2025_1-2", "2025-03-01", ["a_2_2056.tif"]),  # no matching asset
    ]
    out = fetch.select(items, {"asset_regex": r"_0\.1_"})
    assert [(it["id"], key) for it, key, _ in out] == [("dop_2025_1-1", "a_0.1_2056.tif")]


def test_select_pinned_year():
    items = [
        _item("dop_2021_1-1", "2021-06-01", ["x.tif"]),
        _item("dop_2025_1-1", "2025-03-01", ["x.tif"]),
    ]
    out = fetch.select(items, {"asset_regex": "x", "year": 2021})
    assert [it["id"] for it, _, _ in out] == ["dop_2021_1-1"]


def test_mesh_index_select_bbox_overlap_and_level():
    index = {
        "tiles": [
            {"level": 2, "bbox_lv95": [0, 0, 10, 10]},
            {"level": 2, "bbox_lv95": [20, 20, 30, 30]},
            {"level": 1, "bbox_lv95": [0, 0, 10, 10]},
        ]
    }
    assert mesh_index.select(index, (5, 5, 15, 15), 2) == [index["tiles"][0]]


def test_resolve_prefers_first_available():
    assert resolve(["b", "c"], {"prefer": ["a", "b", "c"]}, "x") == "b"


def test_resolve_pinned_model_must_exist():
    assert resolve(["m1"], {"model": "m1"}, "x") == "m1"
    with pytest.raises(SystemExit):
        resolve(["m1"], {"model": "m2"}, "x")
    with pytest.raises(SystemExit):
        resolve(["z"], {"prefer": ["a"]}, "x")


def test_mesh_index_select_drops_tiles_outside_area_polygon():
    index = {
        "tiles": [
            {"level": 2, "bbox_lv95": [0, 0, 10, 10]},  # inside the triangle
            {"level": 2, "bbox_lv95": [80, 80, 90, 90]},  # in the bbox, outside the triangle
        ]
    }
    tri = Polygon([(0, 0), (100, 0), (0, 100)])
    assert mesh_index.select(index, tri.bounds, 2, tri) == [index["tiles"][0]]


def test_touches_area_uses_item_footprint():
    # Zürich-Wollishofen around 2682500/1243500; one item there, one in Bern
    area = Polygon([(2682000, 1243000), (2683000, 1243000), (2683000, 1244000), (2682000, 1244000)])
    here = {"bbox": [8.525, 47.335, 8.540, 47.345]}
    bern = {"bbox": [7.43, 46.94, 7.45, 46.96]}
    assert fetch.touches_area(here, area)
    assert not fetch.touches_area(bern, area)
    assert fetch.touches_area(bern, None)
    assert fetch.touches_area({}, area)
