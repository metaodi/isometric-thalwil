"""Camera azimuth helpers (pipeline/render.py) and shift measurement (pipeline/checks.py)."""

import numpy as np
import pytest

from checks import phase_shift
from render import choose_azimuth, downslope_azimuth


def test_downslope_azimuth_points_downhill():
    # terrain rising to the north (row 0 is north): downhill is south (180°)
    dem = np.repeat(np.arange(10, 0, -1, dtype=float)[:, None], 10, axis=1)
    assert downslope_azimuth(dem, 1.0) == pytest.approx(180.0)
    # rising to the east: downhill is west (270°)
    dem = np.repeat(np.arange(10, dtype=float)[None, :], 10, axis=0)
    assert downslope_azimuth(dem, 1.0) == pytest.approx(270.0)


@pytest.mark.parametrize(
    ("downslope", "axis", "expected"),
    [(0, 0, 45), (180, 0, 135), (200, 0, 225), (300, 10, 325)],
)
def test_choose_azimuth_is_diagonal_closest_to_downslope(downslope, axis, expected):
    az = choose_azimuth(downslope, axis)
    assert az == pytest.approx(expected)
    assert (az - axis) % 90 == pytest.approx(45)


def test_phase_shift_recovers_integer_shift():
    rng = np.random.default_rng(0)
    a = rng.random((64, 64))
    b = np.roll(a, shift=(3, -5), axis=(0, 1))
    dy, dx = phase_shift(a, b)
    assert dy == pytest.approx(3, abs=0.3)
    assert dx == pytest.approx(-5, abs=0.3)
