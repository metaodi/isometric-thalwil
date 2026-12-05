import numpy as np
import pytest

from draw import (
    axis_positions,
    block_grid,
    block_region,
    canvas_box,
    finished_mask,
    neighbours,
    pin_weights,
    red_box,
    region_noise,
    tent,
    window_grid,
)


def test_axis_positions_cover_and_clamp():
    assert axis_positions(64, 64, 48) == [0]
    assert axis_positions(160, 64, 48) == [0, 48, 96]
    # shifted grid: starts at -24 + 48 k, clamped into the axis
    assert axis_positions(160, 64, 48, 24) == [0, 24, 72, 96]
    for n in (64, 100, 177, 288):
        for off in (0, 24):
            pos = axis_positions(n, 64, 48, off)
            cov = np.zeros(n, int)
            for p in pos:
                assert 0 <= p <= n - 64
                cov[p : p + 64] += 1
            assert cov.min() >= 1
    with pytest.raises(ValueError):
        axis_positions(50, 64, 48)


def test_window_grid_is_product():
    g = window_grid(64, 160, 64, 48)
    assert g == [(0, 0), (0, 48), (0, 96)]


def test_tent_positive_peak_centre():
    t = tent(64)
    assert t.min() > 0 and t.max() <= 1
    assert t[31, 31] == t.max()
    assert np.allclose(t, t.T) and np.allclose(t, t[::-1])


def test_block_waves_never_touch():
    blocks = block_grid(500, 700, 192)
    assert len(blocks) == 3 * 4
    assert [b["wave"] for b in blocks] == sorted(b["wave"] for b in blocks)
    for b in blocks:
        assert all(o["wave"] != b["wave"] for o in neighbours(b, blocks))
    last = blocks[-1]["core"]
    assert last[2] <= 500 and last[3] <= 700


def test_block_region_clipped_and_large_enough():
    assert block_region((0, 0, 192, 192), 48, 500, 700, 64) == (0, 0, 240, 240)
    assert block_region((192, 192, 384, 384), 48, 500, 700, 64) == (144, 144, 432, 432)
    # a thin last block still gets a full window
    assert block_region((480, 0, 500, 192), 0, 500, 700, 64) == (436, 0, 500, 192)


def test_pin_weights_ramp_into_finished():
    region = (0, 0, 10, 40)
    done = [dict(core=(0, 0, 10, 20))]  # left half finished, right half free
    fin = finished_mask(region, done)
    assert fin[:, :20].all() and not fin[:, 20:].any()
    w = pin_weights(fin, 4)
    assert (w[:, 20:] == 0).all()
    assert np.allclose(w[0, 16:20], [1, 0.75, 0.5, 0.25])
    assert (w[:, :16] == 1).all()


def test_canvas_box_padded_to_cells():
    box = canvas_box([-100, -50, 900, 1000], 256)
    assert box[:2] == [-356, -306]
    assert (box[2] - box[0]) % 16 == 0 and (box[3] - box[1]) % 16 == 0
    assert box[2] >= 1156 and box[3] >= 1256


def test_region_noise_same_cell_same_noise():
    a = region_noise(7, (0, 0, 20, 30), 10, 2)
    b = region_noise(7, (5, 12, 25, 40), 10, 2)
    assert np.array_equal(a[:, 5:20, 12:30], b[:, 0:15, 0:18])
    assert not np.array_equal(a, region_noise(8, (0, 0, 20, 30), 10, 2))


def test_red_box_border_only():
    img = np.full((8, 8, 3), 100, np.uint8)
    out = red_box(img, 2, (255, 0, 0))
    assert (out[0, 3] == [255, 0, 0]).all() and (out[3, 7] == [255, 0, 0]).all()
    assert (out[2:6, 2:6] == 100).all()
