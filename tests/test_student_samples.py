import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "pipeline"))
from student_samples import colour_distance, edge_f1, parse_sample  # noqa: E402


def test_parse_sample():
    assert parse_sample("1796393335432__000003000_2.jpg") == (3000, 2)
    assert parse_sample("notes.txt") is None


def test_edge_f1():
    a = np.zeros((20, 20), bool)
    a[10, :] = True
    assert edge_f1(a, a) == 1.0
    b = np.roll(a, 1, axis=0)  # 1 px off: still matched within 2 px
    assert edge_f1(a, b) == 1.0
    assert edge_f1(a, np.zeros_like(a)) is None


def test_colour_distance():
    a = np.zeros((10, 10, 3), np.uint8)
    b = np.full((10, 10, 3), 3, np.uint8)
    m = np.ones((10, 10), bool)
    assert colour_distance(a, a, m) == 0.0
    assert abs(colour_distance(a, b, m) - np.sqrt(27)) < 1e-6


def test_step_summary():
    from student_samples import step_summary

    rows = [
        {"step": 500, "accepted": True, "colour": 30.0, "fails": []},
        {"step": 500, "accepted": False, "colour": None, "fails": ["water", "invented"]},
        {"step": 1000, "accepted": False, "colour": 20.0, "fails": ["water"]},
    ]
    assert step_summary(rows) == [
        (500, 2, 1, 30.0, {"water": 1, "invented": 1}),
        (1000, 1, 0, 20.0, {"water": 1}),
    ]
