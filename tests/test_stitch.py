import numpy as np
import pytest

from stitch import (
    building_stats,
    half_nearest,
    half_rgba,
    mosaic_window,
    pad_to_grid,
    paint_plan,
    tile_range,
)


def test_mosaic_window_is_union():
    assert mosaic_window([[0, 0, 4, 4], [3, -2, 7, 2]]) == [0, -2, 7, 4]


def test_each_pixel_from_nearest_frame_centre():
    # 1-D lattice in x: frames of 8 px at stride 6, centres at 4, 10, 16
    fp, st = 8, 6
    wins = [[c * st, 0, c * st + fp, fp] for c in range(3)]
    win = mosaic_window(wins)
    owner = np.full((fp, win[2] - win[0]), -1)
    for i, (sx0, sy0, sx1, sy1), (dx0, dy0, dx1, dy1) in paint_plan(wins, fp, st):
        assert (sx1 - sx0, sy1 - sy0) == (dx1 - dx0, dy1 - dy0)
        owner[dy0:dy1, dx0 - win[0] : dx1 - win[0]] = i
    centres = np.array([c * st + fp / 2 for c in range(3)])
    x = np.arange(win[0], win[2]) + 0.5
    nearest = np.abs(x[:, None] - centres[None]).argmin(1)
    assert (owner[fp // 2] == nearest).all()
    assert (owner >= 0).all()


def test_paint_plan_covers_missing_neighbours():
    # an L-shaped set of frames: every pixel of every window is painted
    fp, st = 8, 6
    cells = [(0, 0), (0, 1), (1, 0)]
    wins = [[c * st, r * st, c * st + fp, r * st + fp] for r, c in cells]
    win = mosaic_window(wins)
    painted = np.zeros((win[3] - win[1], win[2] - win[0]), bool)
    for _, _, (dx0, dy0, dx1, dy1) in paint_plan(wins, fp, st):
        painted[dy0 - win[1] : dy1 - win[1], dx0 - win[0] : dx1 - win[0]] = True
    for x0, y0, x1, y1 in wins:
        assert painted[y0 - win[1] : y1 - win[1], x0 - win[0] : x1 - win[0]].all()


def test_building_stats():
    b = np.zeros((4, 5), np.int64)
    b[1:3, 2:4] = 7
    b[0, 0] = 3
    s = {r["id"]: r for r in building_stats(b, 100, -10)}
    assert s[7] == dict(id=7, pixels=4, bbox_px=[102, -9, 104, -7])
    assert s[3]["pixels"] == 1 and s[3]["bbox_px"] == [100, -10, 101, -9]
    assert building_stats(np.zeros((2, 2), np.int64), 0, 0) == []


def test_tile_range_negative_coordinates():
    assert list(tile_range(-600, 10, 512)) == [-2, -1, 0]
    assert list(tile_range(0, 512, 512)) == [0]


def test_pad_to_grid_aligns_origin_and_size():
    a = np.ones((3, 5), np.uint8)
    p, x0, y0 = pad_to_grid(a, -3, 2, 4)
    assert (x0, y0) == (-4, 0) and p.shape == (8, 8)
    assert p[2:5, 1:6].all() and p.sum() == 15


def test_half_rgba_has_no_dark_fringe():
    a = np.zeros((2, 2, 4), np.uint8)
    a[0, 0] = (200, 100, 50, 255)  # one opaque pixel next to transparent black
    h = half_rgba(a)
    assert h.shape == (1, 1, 4)
    assert tuple(h[0, 0, :3]) == (200, 100, 50) and h[0, 0, 3] == 64


def test_half_nearest_keeps_exact_values():
    a = np.arange(16, dtype=np.uint8).reshape(4, 4)
    assert (half_nearest(a) == [[0, 2], [8, 10]]).all()


def test_depth_metres():
    from stitch import depth_metres

    v = np.array([[0, 1, 20]], np.uint16)
    d = depth_metres(v, 4462.0, 0.05)
    assert np.isnan(d[0, 0])
    assert d[0, 1] == pytest.approx(4462.05) and d[0, 2] == pytest.approx(4463.0)
