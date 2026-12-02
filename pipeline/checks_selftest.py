"""Phase 2 – self-test of the teacher checks: damage good drawings on purpose.

    python pipeline/checks_selftest.py --area wollishofen --selection teacher_choice \
        [--model gpt-image-2.6-sunburst] [--save]

For every frame of the selection, the model's drawing (shift undone) is the "ok" case;
each damage below is applied to it and checks.py's check_drawing runs on the result.
A damage is caught when its expected check fires. Prints, per damage, how often it was
caught and which other checks fired, and per metric the values on ok vs. damaged
drawings (to place thresholds between them). --save writes the damaged images to
<frame>/selftest/ for a look.

Damages: shift 3 px (must pass: corrected), shift 6 px, zoom 1 %, delete a block of
buildings, invent a block (copy buildings onto open land), paint a pond, grey water,
orange buildings, brown trees, photo-copy (the render with a reduced palette).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from checks import (  # noqa: E402
    BUILDING,
    ROOF,
    VEG,
    WATER,
    RenderData,
    check_drawing,
    load_drawing,
    selection_dirs,
    thresholds,
)
from common import load_config, write_json  # noqa: E402

BG = (236, 236, 232)


# ---------------------------------------------------------------- damages (pure)
def roll(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.roll(img, (dy, dx), axis=(0, 1))
    return out


def zoom(img: np.ndarray, factor: float) -> np.ndarray:
    h, w = img.shape[:2]
    im = Image.fromarray(img).resize((round(w * factor), round(h * factor)), Image.LANCZOS)
    x0, y0 = (im.width - w) // 2, (im.height - h) // 2
    return np.asarray(im.crop((x0, y0, x0 + w, y0 + h)))


def best_window(score: np.ndarray, size: int, pick=np.argmax) -> tuple[int, int] | None:
    """Top-left corner of the size x size window (stride size/4) with the best sum."""
    h, w = score.shape
    best, pos = None, None
    cands = []
    for y in range(0, h - size + 1, size // 4):
        for x in range(0, w - size + 1, size // 4):
            cands.append(((y, x), float(score[y : y + size, x : x + size].sum())))
    if not cands:
        return None
    vals = np.array([c[1] for c in cands])
    i = int(pick(vals))
    best, pos = vals[i], cands[i][0]
    return pos if best is not None else None


def hsv_set(img: np.ndarray, mask: np.ndarray, hue_deg: float, sat: float) -> np.ndarray:
    h = np.asarray(Image.fromarray(img).convert("HSV")).copy()
    h[..., 0][mask] = int(hue_deg / 360 * 255)
    h[..., 1][mask] = int(sat * 255)
    return np.asarray(Image.fromarray(h, "HSV").convert("RGB"))


def delete_block(img, rd: RenderData, size=192):
    bld = rd.inner & np.isin(rd.ids, (BUILDING, ROOF)) & (rd.bids > 0)
    pos = best_window(bld.astype(float), size)
    if pos is None or bld.sum() < 3000:
        return None
    y, x = pos
    win = np.zeros_like(bld)
    win[y : y + size, x : x + size] = True
    target = ndimage.binary_dilation(bld & win, iterations=4) & win
    rest = win & ~target & rd.inner
    if rest.sum() < 100:
        return None
    out = img.copy()
    out[target] = np.median(img[rest], axis=0).astype(np.uint8)
    return out


def invent_block(img, rd: RenderData, size=160):
    bld = rd.inner & np.isin(rd.ids, (BUILDING, ROOF))
    src = best_window(bld.astype(float), size)
    free = rd.inner & ~ndimage.binary_dilation(bld, iterations=8) & (rd.ids != WATER)
    dst = best_window(free.astype(float), size)
    if src is None or dst is None or bld.sum() < 3000:
        return None
    (ys, xs), (yd, xd) = src, dst
    if free[yd : yd + size, xd : xd + size].mean() < 0.9:
        return None
    out = img.copy()
    patch_mask = bld[ys : ys + size, xs : xs + size]
    out[yd : yd + size, xd : xd + size][patch_mask] = img[ys : ys + size, xs : xs + size][
        patch_mask
    ]
    return out


def paint_pond(img, rd: RenderData, w=180, h=100):
    land = rd.inner & (rd.ids != WATER) & ~rd.water_c
    pos = best_window(land.astype(float), max(w, h))
    if pos is None:
        return None
    y, x = pos
    if land[y : y + h, x : x + w].mean() < 0.95:
        return None
    im = Image.fromarray(img.copy())
    ImageDraw.Draw(im).ellipse((x, y, x + w, y + h), fill=(40, 120, 170))
    return np.asarray(im)


def grey_water(img, rd: RenderData):
    m = rd.ids == WATER
    if (m & rd.inner).sum() < 5000:
        return None
    g = np.asarray(Image.fromarray(img).convert("L"))
    out = img.copy()
    out[m] = np.repeat(g[m][:, None], 3, axis=1)
    return out


def orange_buildings(img, rd: RenderData):
    m = rd.inner & np.isin(rd.ids, (BUILDING, ROOF)) & (rd.bids > 0)
    if m.sum() < 3000:
        return None
    return hsv_set(img, m, 25, 0.8)


def brown_trees(img, rd: RenderData):
    m = rd.inner & (rd.ids == VEG)
    if m.sum() < 5000:
        return None
    return hsv_set(img, m, 30, 0.45)


def photo_copy(img, rd: RenderData):
    im = Image.new("RGBA", rd.rgb.shape[1::-1], (*BG, 255))
    im.alpha_composite(Image.fromarray(np.dstack([rd.rgb, rd.valid.astype(np.uint8) * 255])))
    q = im.convert("RGB").quantize(48, dither=Image.Dither.NONE).convert("RGB")
    return np.asarray(q)


DAMAGES = {  # name: (function, expected check or None = must pass)
    "ok": (lambda img, rd: img, None),
    "shift_3px": (lambda img, rd: roll(img, 2, 2), None),
    "shift_6px": (lambda img, rd: roll(img, 4, -5), "position"),
    "zoom_1pct": (lambda img, rd: zoom(img, 1.01), "zoom"),
    "delete_block": (delete_block, "missing"),
    "invent_block": (invent_block, "invented"),
    "paint_pond": (paint_pond, "water"),
    "grey_water": (grey_water, "water"),
    "orange_buildings": (orange_buildings, "colour"),
    "brown_trees": (brown_trees, "trees"),
    "photo_copy": (photo_copy, "photo-copy"),
}

METRICS = {  # check -> metric(s) shown in the calibration table
    "position": "residual_shift_px",
    "zoom": "zoom_pct",
    "structure": "recall_ratio",
    "missing": "missing_building_share",
    "invented": "invented_cell",
    "water": "water_invented",
    "water_lost": "water_lost",
    "trees": "vegetation_green",
    "green_elsewhere": "green_elsewhere",
    "photo-copy": "detail_corr",
    "colour": "buildings_hue_off_share",
}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--area", required=True)
    ap.add_argument("--selection", required=True)
    ap.add_argument("--projection", default="dimetric")
    ap.add_argument("--model", default="gpt-image-2.6-sunburst")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    th = thresholds(cfg)
    rows = []
    for d in selection_dirs(cfg, args.area, args.selection, args.projection):
        f = d / "teacher" / f"{args.model}_0.png"
        if not f.exists():
            continue
        rd = RenderData(d, th)
        raw = load_drawing(f, rd.rgb.shape[1::-1])
        _, base = check_drawing(rd, raw, th)  # shift undone
        frame = f"{d.parent.parent.name[-5:]}/{d.name}"
        for name, (fn, expect) in DAMAGES.items():
            img = fn(base, rd)
            if img is None:
                continue
            res, _ = check_drawing(rd, img, th)
            caught = (not res["fails"]) if expect is None else (expect in res["fails"])
            rows.append(dict(frame=frame, damage=name, expect=expect, caught=caught, **res))
            if args.save:
                (d / "selftest").mkdir(exist_ok=True)
                Image.fromarray(img).save(d / "selftest" / f"{name}.png")
            print(
                f"{frame:18s} {name:17s} {'ok ' if caught else 'MISS'} fails={res['fails']}",
                flush=True,
            )
    out = cfg["paths"]["out"] / args.area / "selections" / f"{args.selection}_selftest.json"
    write_json(out, rows)

    print("\nper damage: caught / applicable   (other checks that fired)")
    for name, (_, expect) in DAMAGES.items():
        rs = [r for r in rows if r["damage"] == name]
        if not rs:
            continue
        other: dict[str, int] = {}
        for r in rs:
            for f in r["fails"]:
                if f != expect:
                    other[f] = other.get(f, 0) + 1
        print(
            f"  {name:17s} expect {str(expect):11s} {sum(r['caught'] for r in rs)}/{len(rs)}  {other}"
        )

    print("\nmetric values: ok drawings | drawings damaged for that check")
    for check, metric in METRICS.items():
        ok = [r[metric] for r in rows if r["damage"] == "ok" and r[metric] is not None]
        dam = [
            r[metric]
            for r in rows
            if r["expect"] == check.split("_")[0].replace("water", "water")
            and r[metric] is not None
        ]
        print(f"  {metric:24s} ok {sorted(ok)}\n  {'':24s} damaged {sorted(dam)}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
