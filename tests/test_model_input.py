"""Model input convention (model_input.py): background and water tint."""

from pathlib import Path

import numpy as np
import yaml

from checks import hsv, water_coloured
from model_input import composite, render_to_input, tint_water

CFG = yaml.safe_load((Path(__file__).parents[1] / "config.yaml").read_text(encoding="utf-8"))


def test_composite_uses_background_where_transparent():
    rgba = np.zeros((2, 2, 4), np.uint8)
    rgba[0, 0] = (10, 20, 30, 255)
    out = composite(rgba, (236, 236, 232))
    assert tuple(out[0, 0]) == (10, 20, 30)
    assert tuple(out[1, 1]) == (236, 236, 232)


def test_tint_only_touches_water():
    rgb = np.full((2, 2, 3), 100, np.uint8)
    ids = np.array([[3, 1], [1, 1]], np.uint8)
    out = tint_water(rgb, ids, (0, 0, 200), 0.5)
    assert tuple(out[0, 0]) == (50, 50, 150)
    assert (out[ids != 3] == 100).all()


def test_configured_tint_makes_a_grey_brown_river_read_as_water():
    river = np.zeros((4, 4, 4), np.uint8)
    river[...] = (120, 110, 90, 255)  # the Sihl in the mesh texture
    ids = np.full((4, 4), 3, np.uint8)
    sc = CFG["stylize"]
    assert not water_coloured(hsv(river[..., :3])).any()
    assert water_coloured(hsv(render_to_input(river, ids, sc))).all()
    # land stays untouched
    assert (render_to_input(river, np.ones_like(ids), sc) == river[..., :3]).all()


def test_tint_keeps_water_areas_that_already_look_like_water():
    rgb = np.zeros((10, 30, 3), np.uint8)
    rgb[:, :10] = (20, 100, 110)  # lake: teal, already water-coloured
    rgb[:, 20:] = (120, 110, 90)  # river: grey-brown
    ids = np.ones((10, 30), np.uint8)
    ids[:, :10] = 3
    ids[:, 20:] = 3
    out = tint_water(rgb, ids, (45, 120, 150), 0.7, keep_if_water_share=0.5)
    assert (out[:, :10] == rgb[:, :10]).all()  # lake untouched
    assert water_coloured(hsv(out[:, 20:])).all()  # river tinted
    # without the keep rule both areas are tinted
    assert (tint_water(rgb, ids, (45, 120, 150), 0.7)[:, :10] != rgb[:, :10]).any()
