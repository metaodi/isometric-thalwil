"""Global pixel lattice geometry (pipeline/lattice.py)."""

import math

import numpy as np
import pytest
from shapely.geometry import box

from lattice import View, box_px_bounds, frame_id, frame_window, frames_for_region, screen_region

ORIGIN = (2683000.0, 1247000.0)


def test_roundtrip_project_unproject():
    v = View(36, 26.565, 0.345, ORIGIN)
    p = np.array([[2682500.0, 1243500.0, 430.0], [2681000.0, 1245000.0, 500.0]])
    back = v.unproject(v.project(p), p[:, 2])
    assert back == pytest.approx(p, abs=1e-6)


def test_screen_axes():
    v = View(0, 30, 1.0, (0, 0))  # camera north of the target, looking south
    assert v.right == pytest.approx([-1, 0, 0])  # east is screen left
    assert v.up[2] > 0  # higher points appear higher on screen (smaller row)
    assert np.dot(v.right, v.v) == pytest.approx(0)
    assert np.dot(v.up, v.v) == pytest.approx(0)


def test_two_to_one_lines_need_30_degrees():
    # Ground lines at 45° to the view climb sin(elevation) px per px: exact 2:1 pixel
    # lines need 30°; atan(1/2) = 26.565° gives 0.447 (checked against Blender's camera).
    for el, slope in [(30.0, 0.5), (math.degrees(math.atan(0.5)), math.sin(math.atan(0.5)))]:
        v = View(45, el, 1.0, (0, 0))
        a, b = v.project([[0, 0, 0], [10, 0, 0]])
        assert abs((b - a)[1] / (b - a)[0]) == pytest.approx(slope)


def test_height_moves_rows_only():
    v = View(36, 26.565, 0.345, ORIGIN)
    a, b = v.project([[2682000, 1243000, 400], [2682000, 1243000, 450]])
    assert b[0] == pytest.approx(a[0])
    assert b[1] < a[1]
    assert a[1] - b[1] == pytest.approx(50 * math.cos(math.radians(26.565)) / 0.345)


def test_camera_points_share_one_plane():
    v = View(126, 26.565, 0.345, ORIGIN)
    pts = np.array([v.camera_point((c, r)) for c, r in [(0, 0), (5000, -300), (-77, 912)]])
    assert (pts - v.origin) @ v.v == pytest.approx([0, 0, 0], abs=1e-6)


def test_frames_cover_region_with_stride():
    v = View(36, 26.565, 0.345, ORIGIN)
    area = box(2681500, 1243000, 2682500, 1244000)
    region = screen_region(v, area, 400, 460)
    frames = frames_for_region(region, 1024, 768)
    cover = None
    for r, c in frames:
        w = box(*frame_window(r, c, 1024, 768))
        cover = w if cover is None else cover.union(w)
    assert cover.contains(region)
    # neighbours overlap by frame - stride = 256 px
    assert frame_window(0, 1, 1024, 768)[0] == 768
    assert frame_id(-3, 12) == "r-003_c+012"


def test_box_px_bounds_contains_projected_corners():
    v = View(36, 26.565, 0.345, ORIGIN)
    c0, r0, c1, r1 = box_px_bounds(v, (2682000, 1243000, 2682500, 1243500), 400, 470)
    cr = v.project([[2682250, 1243250, 430]])[0]
    assert c0 < cr[0] < c1 and r0 < cr[1] < r1


def test_plane_offset_grows_away_from_camera():
    from lattice import View

    view = View(36, 30, 0.345, (2683000, 1247000))
    o = view.origin
    near = o + view.d * 100  # towards the camera
    far = o - view.d * 250
    assert view.plane_offset([o, near, far]) == pytest.approx([0, -100, 250])
    # points beside the view axis (on the plane) have offset 0
    side = o + view.right * 500 + view.up * 300
    assert view.plane_offset(side)[0] == pytest.approx(0, abs=1e-9)


def test_clip_range_ok():
    from lattice import clip_range_ok

    assert clip_range_ok([-900, 4500], 20000, 1, 40000)
    assert not clip_range_ok([462, 4490], 3000, 1, 6000)  # the 2026-12-01 bug
    assert not clip_range_ok([-5000, 0], 3000, 1, 6000)  # behind the camera


def test_box_corners():
    from lattice import box_corners

    c = box_corners([0, 0, 2, 3], 10, 20)
    assert c.shape == (8, 3)
    assert c.min(0).tolist() == [0, 0, 10] and c.max(0).tolist() == [2, 3, 20]


def test_cells_px_bounds_and_overlaps():
    from lattice import View, box_px_bounds, cell_corners, cells_px_bounds, overlaps

    view = View(36, 30, 0.345, (2683000, 1247000))
    c = cell_corners([107320], [49880], 25.0, [420.0], [450.0])
    assert c.shape == (1, 8, 3)
    b = cells_px_bounds(view, c)[0]
    ref = box_px_bounds(view, [2683000, 1247000, 2683025, 1247025], 420, 450)
    assert b.tolist() == pytest.approx(list(ref))
    assert overlaps(b[None], [b[0] - 1, b[1] - 1, b[0] + 1, b[1] + 1]).tolist() == [True]
    assert overlaps(b[None], [b[2], b[1], b[2] + 10, b[3]]).tolist() == [False]


def test_world_from_depth_inverts_projection():
    from lattice import View

    view = View(126, 30, 0.345, (2683000, 1247000))
    p = np.array([[2682417.3, 1244011.9, 431.2], [2683800.0, 1245000.0, 500.0]])
    q = view.world_from_depth(view.project(p), view.plane_offset(p))
    assert q == pytest.approx(p)
