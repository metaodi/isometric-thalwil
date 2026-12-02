"""Phase 2 – pick teacher frames balanced over place types and directions.

    python pipeline/select_frames.py --area wollishofen [--n 8] [--name teacher_choice]
        [--azimuths 36 126 ...] [--include 36:r-006_c-005 ...] [--exclude ...]

* Reads the class mask (render_mask_ids.png) and building-ID mask of every rendered
  frame of the area (all directions in config render.directions_deg by default) and
  computes per-frame features: visible share, share per class, number and median pixel
  size of the buildings.
* Each frame gets one place type (`place_type`, thresholds in config
  `teacher.place_types`): open_lake, shore, forest_park, large_blocks, residential,
  open_ground, mixed. Frames with too little visible content are left out.
* Selection: round robin over place types, each time the next frame of the type from the
  least used direction, preferring the most "typical" frame (highest score of its type)
  and never two frames whose windows overlap in the same direction.
* Writes out/<area>/selections/<name>.json (frame list + features of all frames) and a
  contact sheet <name>.jpg. Types without a class (rail, old village core) can be added
  by hand with --include AZ:FRAME_ID.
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

CLASS_NAMES = ["background", "ground", "road", "water", "vegetation", "building", "roof"]

DEFAULT_TYPES = {
    "min_visible": 0.5,
    "open_lake_water": 0.5,
    "shore_water": 0.05,
    "forest_veg": 0.45,
    "forest_max_built": 0.12,
    "built_min": 0.15,
    "large_block_px": 4000,
    "open_ground": 0.3,
}
TYPE_ORDER = [
    "residential",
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
    if f["built"] >= t["built_min"]:
        if f["median_building_px"] >= t["large_block_px"]:
            return "large_blocks", f["built"] * f["median_building_px"] / t["large_block_px"]
        return "residential", f["built"] * min(f["n_buildings"], 80) / 80
    if f["ground"] >= t["open_ground"]:
        return "open_ground", f["ground"]
    return "mixed", f["visible"]


def windows_overlap(a: list[int], b: list[int]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def select_balanced(frames: list[dict], n: int, chosen: list[dict] | None = None) -> list[dict]:
    """Round robin over place types (TYPE_ORDER); per type take the best-scored frame
    from the least used direction that does not overlap an already chosen frame of the
    same direction. `frames`: dicts with az, id, type, score, window_px."""
    chosen = list(chosen or [])
    by_type: dict[str, list[dict]] = {}
    for fr in frames:
        if fr["type"] is not None:
            by_type.setdefault(fr["type"], []).append(fr)
    for lst in by_type.values():
        lst.sort(key=lambda fr: (-fr["score"], fr["az"], fr["id"]))
    types = [t for t in TYPE_ORDER if t in by_type]
    while len(chosen) < n and types:
        progressed = False
        for t in list(types):
            if len(chosen) >= n:
                break
            az_use = {}
            for c in chosen:
                az_use[c["az"]] = az_use.get(c["az"], 0) + 1
            ok = [
                fr
                for fr in by_type[t]
                if fr not in chosen
                and not any(
                    c["az"] == fr["az"] and windows_overlap(c["window_px"], fr["window_px"])
                    for c in chosen
                )
            ]
            if not ok:
                types.remove(t)
                continue
            least = min(az_use.get(fr["az"], 0) for fr in ok)
            pick = next(fr for fr in ok if az_use.get(fr["az"], 0) == least)
            chosen.append(pick)
            progressed = True
        if not progressed:
            break
    return chosen


def contact_sheet(sel: list[dict], base: Path, path: Path, thumb=320):
    cols = 4
    rows = (len(sel) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb, rows * (thumb + 18)), (236, 236, 232))
    dr = ImageDraw.Draw(sheet)
    for i, fr in enumerate(sel):
        d = base / f"dimetric_az{int(fr['az']):03d}" / "frames" / fr["id"]
        im = Image.open(d / "render_color.png").convert("RGBA")
        bg = Image.new("RGBA", im.size, (236, 236, 232, 255))
        bg.alpha_composite(im)
        x, y = (i % cols) * thumb, (i // cols) * (thumb + 18)
        sheet.paste(bg.convert("RGB").resize((thumb, thumb), Image.LANCZOS), (x, y + 18))
        dr.text((x + 4, y + 3), f"{fr['az']:g}° {fr['id']} {fr['type']}", fill=(0, 0, 0))
    dr.text((4, sheet.height - 14), "© swisstopo / Stadt Zürich", fill=(80, 80, 80))
    sheet.save(path, quality=88)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--area", required=True)
    ap.add_argument("--azimuths", nargs="*", type=float)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--name", default="teacher_choice")
    ap.add_argument("--include", nargs="*", default=[], help="AZ:FRAME_ID chosen by hand")
    ap.add_argument("--exclude", nargs="*", default=[], help="AZ:FRAME_ID never chosen")
    args = ap.parse_args()
    cfg = load_config()
    base = cfg["paths"]["out"] / args.area
    tcfg = cfg.get("teacher", {}).get("place_types", {})
    azs = args.azimuths or cfg["render"]["directions_deg"]

    frames = []
    for az in azs:
        fdir = base / f"dimetric_az{int(az):03d}" / "frames"
        for d in sorted(p for p in fdir.iterdir() if (p / "render_mask_ids.png").exists()):
            meta = json.loads((d / "frame.json").read_text())
            ids = np.asarray(Image.open(d / "render_mask_ids.png"))
            code = np.asarray(Image.open(d / "render_building_ids.png").convert("RGB"))
            code = code.astype(np.int64)
            bids = (code[..., 0] << 16) | (code[..., 1] << 8) | code[..., 2]
            f = frame_features(ids, bids)
            t, s = place_type(f, tcfg)
            frames.append(
                dict(
                    az=float(az), id=d.name, type=t, score=round(s, 4), window_px=meta["window_px"]
                )
                | f
            )
    key = {f"{fr['az']:g}:{fr['id']}": fr for fr in frames}
    excluded = set(args.exclude)
    manual = [key[k] for k in args.include]
    pool = [fr for k, fr in key.items() if k not in excluded]
    sel = select_balanced(pool, args.n, manual)

    counts: dict[str, int] = {}
    for fr in frames:
        counts[str(fr["type"])] = counts.get(str(fr["type"]), 0) + 1
    print(f"{len(frames)} frames in {len(azs)} directions; types: {counts}")
    for fr in sel:
        print(
            f"  {fr["az"]:5g} deg {fr['id']}  {str(fr['type']):12s} score {fr['score']:.2f}  "
            f"built {fr['built']:.2f} veg {fr['vegetation']:.2f} water {fr['water']:.2f} "
            f"n_bld {fr['n_buildings']} med {fr['median_building_px']}px"
        )
    out = base / "selections"
    out.mkdir(exist_ok=True)
    write_json(out / f"{args.name}.json", {"selected": sel, "frames": frames})
    contact_sheet(sel, base, out / f"{args.name}.jpg")
    print(f"-> {out / (args.name + '.json')}, contact sheet {args.name}.jpg")


if __name__ == "__main__":
    main()
