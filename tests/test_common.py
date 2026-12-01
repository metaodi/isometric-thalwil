"""Tile geometry and LV95 helpers (pipeline/common.py)."""

import pytest

from common import (
    Tile,
    bbox_lv95_to_wgs84,
    bbox_wgs84_to_lv95,
    tile_from_config,
    wgs84_to_lv95,
    write_json,
)


def test_core_and_ext_extents():
    t = Tile(cx=2_683_000.0, cy=1_248_000.0, size=250.0, buffer=50.0)
    assert t.core == (2_682_875.0, 1_247_875.0, 2_683_125.0, 1_248_125.0)
    assert t.ext == (2_682_825.0, 1_247_825.0, 2_683_175.0, 1_248_175.0)


def test_tile_centre_is_snapped_to_whole_metres():
    cfg = {"tile": {"center_lv95": [2683000.4, 1247999.6], "size_m": 250, "buffer_m": 50}}
    t = tile_from_config(cfg)
    assert (t.cx, t.cy) == (2683000.0, 1248000.0)


def test_wgs84_to_lv95_zurich_hb():
    # Zürich HB, roughly; LV95 has the 2/1 million false easting/northing
    e, n = wgs84_to_lv95(8.5402, 47.3782)
    assert e == pytest.approx(2_683_200, abs=150)
    assert n == pytest.approx(1_248_100, abs=150)


def test_ext_wgs84_contains_tile_centre():
    t = Tile(cx=2_683_000.0, cy=1_248_000.0, size=250.0, buffer=50.0)
    lon0, lat0, lon1, lat1 = t.ext_wgs84()
    assert lon0 < 8.54 < lon1
    assert lat0 < 47.378 < lat1


def test_write_json_creates_parents(tmp_path):
    path = tmp_path / "a" / "b.json"
    write_json(path, {"x": 1})
    assert path.read_text() == '{\n  "x": 1\n}'


def test_bbox_conversions_enclose_the_input():
    bbox = (2_682_000.0, 1_243_000.0, 2_683_000.0, 1_244_000.0)
    back = bbox_wgs84_to_lv95(bbox_lv95_to_wgs84(bbox))
    assert back[0] <= bbox[0] and back[1] <= bbox[1]
    assert back[2] >= bbox[2] and back[3] >= bbox[3]
    assert back == pytest.approx(bbox, abs=20)  # only slightly larger
