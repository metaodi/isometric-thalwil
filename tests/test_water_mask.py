import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "pipeline"))
from build_scene import water_mask  # noqa: E402

WC = dict(
    seed_lake_clearance_m=10,
    fill_above_m=0.3,
    fill_below_m=1.0,
    fill_max_m=40,
    fill_max_slope=0.03,
)
RES = 1.0


def scene():
    """100 x 100 m: lake strip on the left (x < 20, at 406 m), a flat valley below lake
    level (400 m) with a river channel at 398 m (rows 40-60), a hillside on the right."""
    dem = np.full((100, 100), 400.0)
    dem[:, :20] = 405.9
    dem[40:61, 20:80] = 398.0
    dem[:, 80:] = 400.0 + (np.arange(20) * 0.5)[None, :]  # 50 % slope
    near_lake = np.zeros_like(dem, bool)
    near_lake[:, :22] = True
    seeds = np.zeros_like(near_lake)
    level = np.zeros_like(dem)
    seeds[50, 60] = True  # one sparse LiDAR water point on the river
    level[50, 60] = 398.0
    return dem, near_lake, seeds, level


def test_valley_below_lake_level_is_not_water():
    dem, near_lake, seeds, level = scene()
    w = water_mask(dem, RES, 406.0, near_lake, seeds, level, WC)
    assert w[:, :20].all()  # the lake
    assert not w[10, 40] and not w[90, 40]  # dry valley floor at 400 m


def test_sparse_river_point_grows_along_the_channel():
    dem, near_lake, seeds, level = scene()
    w = water_mask(dem, RES, 406.0, near_lake, seeds, level, WC)
    assert w[44:57, 30:76].all()  # all but the smoothed banks
    assert not w[:, 85:].any()  # not up or down the hillside


def test_without_lake_polygons_the_old_rule_applies():
    dem, _, seeds, level = scene()
    w = water_mask(dem, RES, 406.0, None, seeds, level, WC)
    assert w[10, 40]  # everything below lake level
