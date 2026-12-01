"""Pinned production decisions in config.yaml (see CLAUDE.md "Known quirks")."""

import math
from pathlib import Path

import pytest
import yaml

CFG = yaml.safe_load((Path(__file__).parents[1] / "config.yaml").read_text(encoding="utf-8"))


def test_camera_azimuth_is_pinned():
    # 'auto' flips between near-tie diagonals on larger tiles
    assert CFG["render"]["azimuth_deg"] == 36


def test_dimetric_is_exact_2_to_1():
    el = CFG["render"]["projections"]["dimetric"]["elevation_deg"]
    # lines at 45° to the view climb sin(el) px per px -> 2:1 needs 30° (not atan(1/2))
    assert math.sin(math.radians(el)) == pytest.approx(0.5)
