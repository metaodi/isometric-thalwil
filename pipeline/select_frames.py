"""Phase 2 – pick teacher frames balanced over place types and directions.

    python pipeline/select_frames.py --areas wollishofen innenstadt ... --n 400 --holdout 20 \
        --max-overlap 0.25 --name train_v1 [--azimuths 36 126 ...]
        [--include AREA:AZ:ID ...] [--exclude AREA:AZ:ID ...]

* Reads the class mask (render_mask_ids.png) and building-ID mask of every rendered
  frame of the areas (all directions in config render.directions_deg by default) and
  computes per-frame features: visible share, share per class, number and median pixel
  size of the buildings.
* Each frame gets one place type (`place_type`, thresholds in config
  `teacher.place_types`): open_lake, shore, forest_park, large_blocks, residential,
  open_ground, mixed. Frames with too little visible content are left out.
* Selection: round robin over place types, each time the next frame of the type from the
  least used direction (then area), preferring the most "typical" frame (highest score
  of its type). Held-out frames (--holdout) are picked first, never overlap each other,
  and no training frame overlaps them; training frames may share up to --max-overlap of
  their window with each other (0.25 = lattice neighbours).
* Writes out/selections/<name>.json ("selected": frames with area and split
  train/holdout, "frames": features of all frames) and a contact sheet <name>.jpg.
  Frames can be forced in or out by hand with --include / --exclude AREA:AZ:FRAME_ID.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from common import load_config, write_json  # noqa: E402

PROJECTION = "dimetric"


def frame_key(fr: dict) -> str:
    return f"{fr.get('area')}:{fr['az']:g}:{fr['id']}"


def frame_dir(out_root: Path, fr: dict, projection: str = PROJECTION) -> Path:
    return out_root / fr["area"] / f"{projection}_az{int(fr['az']):03d}" / "frames" / fr["id"]


def frame_label(d: Path) -> str:
    """'wollishofen/az036/r-007_c-003' for a frame directory."""
    return f"{d.parent.parent.parent.name}/{d.parent.parent.name[-5:]}/{d.name}"


def selection_path(out_root: Path, name: str) -> Path:
    return out_root / "selections" / f"{name}.json"


def load_selection(out_root: Path, name: str) -> list[dict]:
    return json.loads(selection_path(out_root, name).read_text())["selected"]


CLASS_NAMES = ["background", "ground", "road", "water", "vegetation", "building", "roof"]

DEFAULT_TYPES = {
    "min_visible": 0.5,
    "open_lake_water": 0.5,
    "shore_water": 0.15,  # below: a river through town counts as its land type
    "forest_veg": 0.45,
    "forest_max_built": 0.12,
    "built_min": 0.15,
    "dense_built": 0.45,  # old town, perimeter blocks (built share ~90th percentile)
    "large_block_px": 2500,
    "open_ground": 0.3,
}
TYPE_ORDER = [
    "residential",
    "dense",
    "large_blocks",
    "shore",
    "forest_park",
    "open_ground",
    "open_lake",
    "mixed",
]


def frame_features(ids: np.ndarray, bids: np.ndarray) -> dict:
    """Class shares of the visible part plus building count / median pixel size."""
    visible = ids > 0
    vis = float(visible.mean())
    counts = np.bincount(ids[visible].ravel(), minlength=len(CLASS_NAMES))
    shares = counts / max(int(visible.sum()), 1)
    _, sizes = np.unique(bids[bids > 0], return_counts=True)
    sizes = sizes[sizes >= 50]  # ignore slivers cut by the frame edge or occlusion
    f = {"visible": round(vis, 4)}
    for k, name in enumerate(CLASS_NAMES[1:], start=1):
        f[name] = round(float(shares[k]), 4)
    f["built"] = round(f["building"] + f["roof"], 4)
    f["n_buildings"] = int(len(sizes))
    f["median_building_px"] = int(np.median(sizes)) if len(sizes) else 0
    return f


def place_type(f: dict, t: dict | None = None) -> tuple[str | None, float]:
    """(type, score) of a frame; type None if it shows too little. Score ranks how
    typical the frame is for its type (higher = clearer example)."""
    t = {**DEFAULT_TYPES, **(t or {})}
    if f["visible"] < t["min_visible"]:
        return None, 0.0
    if f["water"] >= t["open_lake_water"]:
        return "open_lake", f["water"]
    if f["water"] >= t["shore_water"]:
        # best shore frames have land and water in similar amounts
        return "shore", 1.0 - abs(f["water"] - 0.35)
    if f["vegetation"] >= t["forest_veg"] and f["built"] < t["forest_max_built"]:
        return "forest_park", f["vegetation"]
    if f["built"] >= t["dense_built"]:
        return "dense", f["built"]
    if f["built"] >= t["built_min"]:
        if f["median_building_px"] >= t["large_block_px"]:
            return "large_blocks", f["built"] * f["median_building_px"] / t["large_block_px"]
        return "residential", f["built"] * min(f["n_buildings"], 80) / 80
    if f["ground"] >= t["open_ground"]:
        return "open_ground", f["ground"]
    return "mixed", f["visible"]


def windows_overlap(a: list[int], b: list[int]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def overlap_fraction(a: list[int], b: list[int]) -> float:
    """Shared area of two windows [x0, y0, x1, y1] as a share of window a."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]))


def place(fr: dict) -> tuple:
    """Frames can only overlap within one area and direction (one lattice)."""
    return (fr.get("area"), fr["az"])


def too_close(fr: dict, others: list[dict], max_overlap: float) -> bool:
    return any(
        place(c) == place(fr) and overlap_fraction(c["window_px"], fr["window_px"]) > max_overlap
        for c in others
    )


def select_balanced(
    frames: list[dict],
    n: int,
    chosen: list[dict] | None = None,
    max_overlap: float = 0.0,
    avoid: list[dict] | None = None,
) -> list[dict]:
    """Round robin over place types (TYPE_ORDER); per type take the best-scored frame
    from the least used direction (then least used area) that overlaps no chosen frame
    of the same area and direction by more than max_overlap, and no `avoid` frame at
    all. `frames`: dicts with az, id, type, score, window_px (and area)."""
    chosen = list(chosen or [])
    avoid = list(avoid or [])
    by_type: dict[str, list[dict]] = {}
    for fr in frames:
        if fr["type"] is not None and not too_close(fr, avoid, 0.0):
            by_type.setdefault(fr["type"], []).append(fr)
    for lst in by_type.values():
        lst.sort(key=lambda fr: (-fr["score"], str(fr.get("area")), fr["az"], fr["id"]))
    types = [t for t in TYPE_ORDER if t in by_type]
    while len(chosen) < n and types:
        progressed = False
        for t in list(types):
            if len(chosen) >= n:
                break
            az_use: dict = {}
            area_use: dict = {}
            for c in chosen:
                az_use[c["az"]] = az_use.get(c["az"], 0) + 1
                area_use[c.get("area")] = area_use.get(c.get("area"), 0) + 1
            ok = [
                fr
                for fr in by_type[t]
                if fr not in chosen and not too_close(fr, chosen, max_overlap)
            ]
            if not ok:
                types.remove(t)
                continue
            pick = min(
                ok,
                key=lambda fr: (az_use.get(fr["az"], 0), area_use.get(fr.get("area"), 0)),
            )
            chosen.append(pick)
            progressed = True
        if not progressed:
            break
    return chosen


def contact_sheet(sel: list[dict], out_root: Path, path: Path, thumb=256, cols=8):
    rows = (len(sel) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb, rows * (thumb + 18)), (236, 236, 232))
    dr = ImageDraw.Draw(sheet)
    for i, fr in enumerate(sel):
        d = frame_dir(out_root, fr)
        im = Image.open(d / "render_color.png").convert("RGBA")
        bg = Image.new("RGBA", im.size, (236, 236, 232, 255))
        bg.alpha_composite(im)
        x, y = (i % cols) * thumb, (i // cols) * (thumb + 18)
        sheet.paste(bg.convert("RGB").resize((thumb, thumb), Image.LANCZOS), (x, y + 18))
        label = f"{fr.get('area', '')[:5]} {fr['az']:g} {fr['id']} {fr['type']}"
        if fr.get("split") == "holdout":
            label = "HOLDOUT " + label
        dr.text((x + 4, y + 3), label[: thumb // 6], fill=(0, 0, 0))
    dr.text((4, sheet.height - 14), "(c) swisstopo / Stadt Zuerich", fill=(80, 80, 80))
    sheet.save(path, quality=88)


def frame_features_of(d: Path) -> dict:
    ids = np.asarray(Image.open(d / "render_mask_ids.png"))
    code = np.asarray(Image.open(d / "render_building_ids.png").convert("RGB")).astype(np.int64)
    bids = (code[..., 0] << 16) | (code[..., 1] << 8) | code[..., 2]
    return frame_features(ids, bids)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--areas", nargs="+", required=True)
    ap.add_argument("--azimuths", nargs="*", type=float)
    ap.add_argument("--n", type=int, default=8, help="training frames")
    ap.add_argument("--holdout", type=int, default=0, help="held-out frames (no overlap)")
    ap.add_argument(
        "--max-overlap",
        type=float,
        default=0.0,
        help="max shared window share between two training frames (0.25 = neighbours)",
    )
    ap.add_argument("--name", default="teacher_choice")
    ap.add_argument("--include", nargs="*", default=[], help="AREA:AZ:FRAME_ID chosen by hand")
    ap.add_argument("--exclude", nargs="*", default=[], help="AREA:AZ:FRAME_ID never chosen")
    args = ap.parse_args()
    cfg = load_config()
    out_root = cfg["paths"]["out"]
    tcfg = cfg.get("teacher", {}).get("place_types", {})
    azs = args.azimuths or cfg["render"]["directions_deg"]

    frames = []
    for area in args.areas:
        for az in azs:
            fdir = out_root / area / f"dimetric_az{int(az):03d}" / "frames"
            if not fdir.exists():
                print(f"  {area} {az:g}: no frames rendered - skipped")
                continue
            for d in sorted(p for p in fdir.iterdir() if (p / "render_mask_ids.png").exists()):
                meta = json.loads((d / "frame.json").read_text())
                f = frame_features_of(d)
                t, s = place_type(f, tcfg)
                frames.append(
                    dict(
                        area=area,
                        az=float(az),
                        id=d.name,
                        type=t,
                        score=round(s, 4),
                        window_px=meta["window_px"],
                    )
                    | f
                )
    key = {frame_key(fr): fr for fr in frames}
    excluded = set(args.exclude)
    pool = [fr for k, fr in key.items() if k not in excluded]
    manual = [key[k] for k in args.include]
    # held-out frames first, mutually apart; training frames then keep clear of them
    hold = select_balanced(pool, args.holdout) if args.holdout else []
    train = select_balanced(
        [fr for fr in pool if fr not in hold], args.n, manual, args.max_overlap, avoid=hold
    )
    sel = [fr | {"split": "train"} for fr in train] + [fr | {"split": "holdout"} for fr in hold]

    def count(items, field):
        c: dict = {}
        for fr in items:
            c[str(fr[field])] = c.get(str(fr[field]), 0) + 1
        return c

    print(f"{len(frames)} frames in {len(args.areas)} area(s) x {len(azs)} directions")
    print(f"  types (all): {count(frames, 'type')}")
    print(f"  train {len(train)}: types {count(train, 'type')}")
    print(f"         areas {count(train, 'area')}, directions {count(train, 'az')}")
    print(f"  holdout {len(hold)}: types {count(hold, 'type')}, areas {count(hold, 'area')}")
    out = out_root / "selections"
    out.mkdir(exist_ok=True)
    write_json(out / f"{args.name}.json", {"selected": sel, "frames": frames})
    contact_sheet(sel, out_root, out / f"{args.name}.jpg")
    print(f"-> {out / (args.name + '.json')}, contact sheet {args.name}.jpg")


if __name__ == "__main__":
    main()
