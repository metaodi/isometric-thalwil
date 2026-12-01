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
    assert el == pytest.approx(math.degrees(math.atan(0.5)), abs=1e-3)
