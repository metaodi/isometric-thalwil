"""Area boundary, edge band and lake strip (pipeline/area.py)."""

import pytest
from shapely.geometry import box, mapping

from area import build_area, select_quarters


def _feature(qnr, geom):
    return {"properties": {"qnr": qnr}, "geometry": mapping(geom)}


QUARTERS = [_feature(21, box(0, 0, 10, 10)), _feature(22, box(10, 0, 20, 10))]


def test_select_quarters_by_number_and_all():
    assert select_quarters(QUARTERS, [21]).area == 100
    assert select_quarters(QUARTERS, ["21", 22]).area == 200
    assert select_quarters(QUARTERS, "all").area == 200


def test_select_quarters_unknown_number():
    with pytest.raises(SystemExit):
        select_quarters(QUARTERS, [99])


def test_build_area_removes_lake_and_adds_band_and_strip():
    # quarter reaches 1000 m into a lake that starts at x = 1000
    boundary = box(0, 0, 2000, 1000)
    lake = box(1000, -5000, 9000, 5000)
    g = build_area(boundary, lake, edge_band_m=150, lake_strip_m=300)
    assert g["land"].bounds == (0, 0, 1000, 1000)
    x0, y0, x1, y1 = g["render_area"].bounds
    assert x0 == pytest.approx(-150, abs=1)  # edge band on land
    assert x1 == pytest.approx(1300, abs=1)  # lake strip wider than the edge band
    assert (y0, y1) == pytest.approx((-300, 1300), abs=1)  # strip wraps the corners
    # on land the band stays narrow: no 300 m strip south of the land part
    assert not g["render_area"].contains(box(400, -300, 600, -200))
    assert g["render_area"].contains(g["land"])
