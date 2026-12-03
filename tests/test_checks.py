"""Teacher checks (checks.py) and the self-test damages (checks_selftest.py)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from checks import (
    DEFAULTS,
    building_recall,
    cell_density_excess,
    colour_edges,
    failed_checks,
    hsv,
    part_colour_off,
    shift_and_zoom,
    silhouettes,
    unshift,
    water_coloured,
)
from checks_selftest import DAMAGES, roll, zoom

CFG = yaml.safe_load((Path(__file__).parents[1] / "config.yaml").read_text(encoding="utf-8"))


def _scene(n=256, seed=0):
    """Random blocky RGB image with plenty of edges."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (n // 8, n // 8, 3), dtype=np.uint8)
    return np.kron(small, np.ones((8, 8, 1), dtype=np.uint8))


def test_shift_measured_and_undone():
    img = _scene()
    moved = roll(img, 2, -3)
    soft = np.ones(img.shape[:2])
    dy, dx, z = shift_and_zoom(colour_edges(img) * soft, colour_edges(moved) * soft)
    assert dy == pytest.approx(2, abs=0.2) and dx == pytest.approx(-3, abs=0.2)
    assert abs(z) < 0.002
    back = unshift(moved, dy, dx)
    assert np.abs(back[20:-20, 20:-20].astype(int) - img[20:-20, 20:-20]).mean() < 3


def test_zoom_measured():
    img = _scene(512)
    soft = np.ones(img.shape[:2])
    _, _, z = shift_and_zoom(colour_edges(img) * soft, colour_edges(zoom(img, 1.01)) * soft)
    assert z == pytest.approx(0.01, abs=0.004)


def test_silhouettes_depth_jump_and_outline():
    depth = np.full((10, 10), 100.0)
    depth[:, 5:] = 90.0  # 10 m jump between column 4 and 5
    bids = np.zeros((10, 10), np.int64)
    bids[2:4, 1:3] = 7
    e = silhouettes(depth, bids, 2.0)
    assert e[:, 4].all() and e[:, 5].all()
    assert e[2, 1] and e[1, 1] and not e[8, 1]


def test_building_recall_counts_outline_hits():
    bids = np.zeros((60, 60), np.int64)
    bids[10:40, 10:40] = 3
    outline = silhouettes(np.zeros((60, 60)), bids, 1.0)
    assert building_recall(outline, np.ones_like(outline), bids, 300)[3][0] == 1.0
    assert building_recall(outline, np.zeros_like(outline), bids, 300)[3][0] == 0.0
    assert building_recall(outline, np.ones_like(outline), bids, 5000) == {}


def test_cell_density_excess():
    base = np.ones((128, 128), bool)
    a = np.zeros_like(base)
    a[0:64, 0:64] = True
    assert cell_density_excess(a, np.zeros_like(a), base) == pytest.approx(1.0)
    assert cell_density_excess(a, a, base) == 0.0


def test_water_and_hue_helpers():
    lake = np.full((4, 4, 3), (40, 120, 150), np.uint8)
    grass = np.full((4, 4, 3), (80, 140, 60), np.uint8)
    assert water_coloured(hsv(lake)).all()
    assert not water_coloured(hsv(grass)).any()


def test_part_colour_off_flags_recoloured_parts():
    ids = np.full((40, 40), 6, np.uint8)  # all roof
    bids = np.ones((40, 40), np.int64)
    red = np.full((40, 40, 3), (200, 60, 50), np.uint8)
    blue = np.full((40, 40, 3), (50, 60, 200), np.uint8)
    grey = np.full((40, 40, 3), (150, 150, 150), np.uint8)
    th = {**DEFAULTS}
    assert part_colour_off(hsv(red), hsv(red), bids, ids, th)[1] == 0.0
    assert part_colour_off(hsv(red), hsv(blue), bids, ids, th)[1] == 1.0
    assert part_colour_off(hsv(grey), hsv(red), bids, ids, th)[1] == 1.0  # grey -> coloured


def _res(**kw):
    r = dict(
        measurable=True,
        shift_px=1.5,
        residual_shift_px=0.1,
        zoom_pct=0.1,
        recall_ratio=0.95,
        missing_building_share=0.0,
        invented_cell=0.2,
        water_invented=0.1,
        water_lost=None,
        vegetation_green=1.0,
        green_elsewhere=0.0,
        detail_corr=0.1,
        buildings_hue_off_share=0.05,
    )
    r.update(kw)
    return r


@pytest.mark.parametrize(
    "kw,check",
    [
        (dict(shift_px=6.0, residual_shift_px=6.0), "position"),
        (dict(zoom_pct=1.0), "zoom"),
        (dict(missing_building_share=0.1), "missing"),
        (dict(invented_cell=0.6), "invented"),
        (dict(water_invented=0.9), "water"),
        (dict(water_lost=1.0), "water"),
        (dict(vegetation_green=0.0), "trees"),
        (dict(detail_corr=0.9), "photo-copy"),
        (dict(buildings_hue_off_share=0.6), "colour"),
    ],
)
def test_failed_checks_with_config_thresholds(kw, check):
    th = {**DEFAULTS, **CFG["checks"]}
    assert failed_checks(_res(), th) == []  # a corrected 1.5 px shift passes
    assert check in failed_checks(_res(**kw), th)


def test_unmeasurable_frame_skips_structure():
    th = {**DEFAULTS, **CFG["checks"]}
    assert failed_checks(_res(measurable=False, recall_ratio=0.1), th) == []


def test_config_has_every_threshold():
    assert set(DEFAULTS) <= set(CFG["checks"])


def test_every_damage_expects_a_known_check():
    known = {"position", "zoom", "missing", "invented", "water", "trees", "photo-copy", "colour"}
    assert {e for _, e in DAMAGES.values() if e} <= known


def test_zoom_ignores_unrelated_quadrants():
    rng = np.random.default_rng(1)
    a, b = rng.random((256, 256)), rng.random((256, 256))
    _, _, z_raw = shift_and_zoom(a, b)
    _, _, z = shift_and_zoom(a, b, min_peak=0.017, max_dev_px=12)
    assert z == 0.0 and abs(z_raw) >= 0.0
