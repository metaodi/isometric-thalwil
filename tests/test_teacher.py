"""Teacher frame selection (select_frames.py) and the spending cap (stylize.py)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from select_frames import frame_features, place_type, select_balanced, windows_overlap
from stylize import Budget, est_call_usd, parse_models

CFG = yaml.safe_load((Path(__file__).parents[1] / "config.yaml").read_text(encoding="utf-8"))


def _feat(**kw):
    f = dict(
        visible=1.0,
        ground=0.0,
        road=0.0,
        water=0.0,
        vegetation=0.0,
        building=0.0,
        roof=0.0,
        built=0.0,
        n_buildings=0,
        median_building_px=0,
    )
    f.update(kw)
    return f


def test_frame_features_shares_of_visible_part():
    ids = np.zeros((10, 10), np.uint8)
    ids[:5] = 3  # water, half the frame
    ids[5:, :5] = 5  # building
    ids[5:, 5:] = 6  # roof
    bids = np.zeros((10, 10), np.int64)
    bids[5:] = 7  # one building of 50 px
    f = frame_features(ids, bids)
    assert f["visible"] == 1.0
    assert f["water"] == 0.5 and f["built"] == 0.5
    assert f["n_buildings"] == 1 and f["median_building_px"] == 50


def test_frame_features_ignores_background_and_slivers():
    ids = np.zeros((10, 10), np.uint8)
    ids[:, :5] = 4
    bids = np.zeros((10, 10), np.int64)
    bids[0, 0] = 3  # 1 px sliver
    f = frame_features(ids, bids)
    assert f["visible"] == 0.5 and f["vegetation"] == 1.0
    assert f["n_buildings"] == 0


@pytest.mark.parametrize(
    "kw,expected",
    [
        (dict(visible=0.3, built=0.5), None),
        (dict(water=0.8), "open_lake"),
        (dict(water=0.3, built=0.3), "shore"),
        (dict(vegetation=0.8, built=0.05), "forest_park"),
        (dict(water=0.08, built=0.3), "residential"),
        (dict(built=0.6, n_buildings=150), "dense"),
        (dict(built=0.4, median_building_px=6000, n_buildings=20), "large_blocks"),
        (dict(built=0.4, median_building_px=1200, n_buildings=200), "residential"),
        (dict(ground=0.5, built=0.05), "open_ground"),
        (dict(vegetation=0.4, built=0.1, ground=0.2), "mixed"),
    ],
)
def test_place_type(kw, expected):
    assert place_type(_feat(**kw))[0] == expected


def test_windows_overlap():
    assert windows_overlap([0, 0, 1024, 1024], [768, 0, 1792, 1024])
    assert not windows_overlap([0, 0, 1024, 1024], [1024, 0, 2048, 1024])


def _fr(az, id_, type_, score, x):
    return dict(az=az, id=id_, type=type_, score=score, window_px=[x, 0, x + 1024, 1024])


def test_select_balanced_spreads_types_and_directions():
    frames = [
        _fr(36, "a", "residential", 0.9, 0),
        _fr(36, "b", "residential", 0.8, 5000),
        _fr(126, "c", "residential", 0.5, 0),
        _fr(36, "d", "shore", 0.9, 10000),
        _fr(81, "e", "shore", 0.4, 10000),
        _fr(36, "f", None, 0.0, 20000),
    ]
    sel = select_balanced(frames, 3)
    # one residential, one shore, then the next residential from the unused direction
    assert [s["id"] for s in sel] == ["a", "e", "c"]


def test_select_balanced_skips_overlapping_windows_and_keeps_manual():
    frames = [_fr(36, "a", "residential", 0.9, 0), _fr(36, "b", "residential", 0.8, 500)]
    manual = [_fr(81, "m", "mixed", 0.0, 0)]
    sel = select_balanced(frames, 5, manual)
    assert [s["id"] for s in sel] == ["m", "a"]  # b overlaps a in the same direction


def test_budget_stops_before_cap():
    b = Budget(0.20)
    assert b.allows(0.06)
    for _ in range(3):
        b.charge(None, 0.06)  # no price known -> estimate
    assert b.spent == pytest.approx(0.18)
    assert not b.allows(0.06)
    b2 = Budget(1.0)
    assert b2.charge(0.031, 0.06) == pytest.approx(0.031)  # real cost wins


def test_est_call_usd_from_config():
    m = CFG["stylize"]["models"]
    assert est_call_usd(m["openai"], "gpt-image-2.6-sunburst") > 0
    assert est_call_usd(m["openai"], "some-new-model") > 0  # default
    assert est_call_usd(m["gemini"], "gemini-3-pro-image") > 0
    assert CFG["stylize"]["budget"]["max_usd_per_run"] > 0
    with pytest.raises(SystemExit):
        est_call_usd({}, "x")


def test_parse_models():
    assert parse_models(["openai", "gemini=gemini-3-pro-image"]) == [
        ("openai", None),
        ("gemini", "gemini-3-pro-image"),
    ]
    with pytest.raises(SystemExit):
        parse_models(["midjourney"])


def test_overlap_fraction_of_lattice_neighbours():
    from select_frames import overlap_fraction

    a = [0, 0, 1024, 1024]
    assert overlap_fraction(a, [768, 0, 1792, 1024]) == 0.25  # side neighbour (stride 768)
    assert overlap_fraction(a, [768, 768, 1792, 1792]) == 0.0625  # diagonal neighbour
    assert overlap_fraction(a, [1024, 0, 2048, 1024]) == 0.0


def test_neighbours_allowed_with_max_overlap_but_never_next_to_holdout():
    def fr(area, x, score):
        return dict(
            area=area,
            az=36.0,
            id=f"{area}{x}",
            type="residential",
            score=score,
            window_px=[x, 0, x + 1024, 1024],
        )

    frames = [fr("a", 0, 0.9), fr("a", 768, 0.8), fr("a", 1536, 0.7), fr("b", 0, 0.6)]
    assert len(select_balanced(frames, 4)) == 3  # a0 and a1536 do not touch, a768 overlaps
    assert len(select_balanced(frames, 4, max_overlap=0.25)) == 4
    # a held-out frame keeps every overlapping frame (same area + direction) out
    sel = select_balanced(frames, 4, max_overlap=0.25, avoid=[frames[0]])
    assert [s["id"] for s in sel] == ["a1536", "b0"]


def test_teacher_frame_state():
    from teacher_run import frame_state

    assert frame_state(None, 3) == "todo"
    f = {"file": "x.png"}
    assert frame_state({"attempts": [f]}, 3) == "todo"
    assert frame_state({"attempts": [f, f, f]}, 3) == "failed"
    # API errors (no drawing, e.g. out of credit) don't use up attempts
    err = {"error": "OpenAI 429: insufficient_quota"}
    assert frame_state({"attempts": [f, err, err, f]}, 3) == "todo"
    assert frame_state({"attempts": [{}], "accepted": "x_t0.png"}, 3) == "accepted"


def test_shared_budget_reserves_then_settles():
    from teacher_run import SharedBudget

    b = SharedBudget(0.13)
    assert b.reserve(0.065) and b.reserve(0.065)
    assert not b.reserve(0.065)  # two calls in flight fill the cap
    b.settle(0.05, 0.065)  # real cost lower than the estimate frees room
    assert b.spent == pytest.approx(0.115)
    b.settle(None, 0.065)  # unknown cost: the estimate stays charged
    assert b.spent == pytest.approx(0.115)


def test_sample_per_type_caps_and_is_seeded():
    from teacher_sheet import sample_per_type

    rows = [{"type": t, "frame": f"{t}{i}"} for t in ("a", "b") for i in range(5)]
    rows += [{"type": "c", "frame": "c0"}]
    s = sample_per_type(rows, 2, seed=1)
    assert [r["type"] for r in s] == ["a", "a", "b", "b", "c"]
    assert s == sample_per_type(list(reversed(rows)), 2, seed=1)
