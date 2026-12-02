"""Automatic checks for teacher drawings (first version; see ROADMAP Phase 2).

    python pipeline/checks.py --tile zh_wollishofen [--glob 'openai_teacher_*.png']

Compares each drawing in out/<tile>/<projection>/stylized/ with its render:
* position: global shift (phase correlation of edge maps, sub-pixel) and zoom
  (shift measured separately in the four image quadrants). Basel: <= 1 px, <= 0.2 %.
* structure: share of depth-discontinuity edges of the render that have a drawn edge
  within 2 px (Basel: >= 87 %), and share of drawn strong edges that have no render
  edge (depth, normal or class) within 3 px ("invented outlines").
* water: pixels with a water-like colour outside the water class (and vice versa).
* flat: share of pixels whose 3x3 neighbourhood is nearly uniform (London's photo-copy
  check: a filtered photo is not flat, pixel art mostly is).
* colour: per building (ID mask), the hue difference between render and drawing.
Writes stylized/checks.json and prints a table. Thresholds are in config.yaml (checks).

    python pipeline/checks.py --area wollishofen --selection teacher_choice

checks every selected frame's <frame>/teacher/ drawings (summary in
selections/<name>_checks.json).
"""

from __future__ import annotations

import argparse
import colorsys
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from common import load_config, write_json  # noqa: E402


def gray(rgb):
    return np.asarray(Image.fromarray(rgb).convert("L"), float)


def edge_mag(img: np.ndarray, blur=1.0) -> np.ndarray:
    g = np.asarray(
        Image.fromarray(img.astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur)), float
    )
    return np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1))


def phase_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Sub-pixel shift (dy, dx) of b relative to a via phase correlation."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa, fb = np.fft.fft2(a * win), np.fft.fft2(b * win)
    r = fa.conj() * fb
    r /= np.abs(r) + 1e-9
    c = np.fft.ifft2(r).real
    y, x = np.unravel_index(np.argmax(c), c.shape)

    def sub(cm, cp, c0):
        d = cm - 2 * c0 + cp
        return 0.0 if d == 0 else 0.5 * (cm - cp) / d

    h, w = c.shape
    dy = y + sub(c[(y - 1) % h, x], c[(y + 1) % h, x], c[y, x])
    dx = x + sub(c[y, (x - 1) % w], c[y, (x + 1) % w], c[y, x])
    if dy > h / 2:
        dy -= h
    if dx > w / 2:
        dx -= w
    return float(dy), float(dx)


def check_dir(d: Path, sub: str, pattern: str, th: dict) -> list[dict]:
    """Check every drawing d/sub/<pattern> against the render in d; writes checks.json."""
    rgba = np.asarray(Image.open(d / "render_color.png").convert("RGBA"))
    valid = rgba[..., 3] > 127
    inner = ndimage.binary_erosion(valid, iterations=6)
    render = rgba[..., :3]
    depth = np.asarray(Image.open(d / "render_depth16.png")).astype(float)
    ids = np.asarray(Image.open(d / "render_mask_ids.png"))
    code = np.asarray(Image.open(d / "render_building_ids.png").convert("RGB")).astype(np.int64)
    bids = (code[..., 0] << 16) | (code[..., 1] << 8) | code[..., 2]

    # render edges: depth discontinuities (geometry) + class/building boundaries
    dz = np.hypot(ndimage.sobel(depth, 0), ndimage.sobel(depth, 1))
    depth_edges = (dz > np.percentile(dz[inner], 92)) & inner
    cls_edges = (
        (ids != np.roll(ids, 1, 0))
        | (ids != np.roll(ids, 1, 1))
        | (bids != np.roll(bids, 1, 0))
        | (bids != np.roll(bids, 1, 1))
    ) & inner
    any_render_edge = (
        depth_edges
        | cls_edges
        | (edge_mag(gray(render)) > np.percentile(edge_mag(gray(render))[inner], 85))
    )
    dist_any = ndimage.distance_transform_edt(~any_render_edge)
    r_edge = edge_mag(gray(render))

    rows = []
    files = sorted((d / sub).glob(pattern))
    ref = [f for f in files if f.name.startswith("input")]
    files = ref[:1] + [f for f in files if not f.name.startswith("input")]
    for f in files:
        out = np.asarray(Image.open(f).convert("RGB").resize(render.shape[1::-1], Image.LANCZOS))
        o_edge = edge_mag(gray(out))
        # position: global and per-quadrant shifts -> zoom estimate
        dy, dx = phase_shift(r_edge * inner, o_edge * inner)
        h, w = inner.shape
        q = {}
        for name, (ys, xs) in {
            "tl": (slice(0, h // 2), slice(0, w // 2)),
            "tr": (slice(0, h // 2), slice(w // 2, w)),
            "bl": (slice(h // 2, h), slice(0, w // 2)),
            "br": (slice(h // 2, h), slice(w // 2, w)),
        }.items():
            q[name] = phase_shift((r_edge * inner)[ys, xs], (o_edge * inner)[ys, xs])
        zoom_x = ((q["tr"][1] + q["br"][1]) - (q["tl"][1] + q["bl"][1])) / 2 / (w / 2)
        zoom_y = ((q["bl"][0] + q["br"][0]) - (q["tl"][0] + q["tr"][0])) / 2 / (h / 2)
        # structure
        o_strong = (o_edge > np.percentile(o_edge[inner], 85)) & inner
        dist_o = ndimage.distance_transform_edt(~o_strong)
        recall = float((dist_o[depth_edges] <= 2).mean())
        invented = float((dist_any[o_strong] > 3).mean())
        # water colour outside water class
        hsv = np.asarray(Image.fromarray(out).convert("HSV")).astype(float)
        bluish = (hsv[..., 0] > 135) & (hsv[..., 0] < 180) & (hsv[..., 1] > 90) & (hsv[..., 2] > 60)
        water_out = float(
            (bluish & inner & (ids != 3)).mean() / max((inner & (ids != 3)).mean(), 1e-9)
        )
        # flat share (3x3 neighbourhood range small)
        g = gray(out)
        rng = ndimage.maximum_filter(g, 3) - ndimage.minimum_filter(g, 3)
        flat = float((rng[inner] < 6).mean())
        # colour per building: hue distance (only reasonably saturated buildings)
        hue_d = []
        for k in np.unique(bids[inner & (bids > 0)]):
            m = inner & (bids == k)
            if m.sum() < 150:
                continue
            a = render[m].mean(0) / 255
            b = out[m].mean(0) / 255
            ha, sa, _ = colorsys.rgb_to_hsv(*a)
            hb, sb, _ = colorsys.rgb_to_hsv(*b)
            if sa < 0.15:
                continue
            dh = abs(ha - hb)
            hue_d.append(min(dh, 1 - dh) * 360)
        hue_med = float(np.median(hue_d)) if hue_d else None
        hue_bad = (
            float(np.mean(np.array(hue_d) > th.get("max_building_hue_deg", 40))) if hue_d else None
        )

        res = dict(
            output=f.name,
            shift_px=round(float(np.hypot(dx, dy)), 2),
            dx=round(dx, 2),
            dy=round(dy, 2),
            zoom_pct=round(100 * max(abs(zoom_x), abs(zoom_y)), 3),
            depth_edge_recall=round(recall, 3),
            invented_edges=round(invented, 3),
            water_colour_outside_water=round(water_out, 4),
            flat_share=round(flat, 3),
            building_hue_median_deg=None if hue_med is None else round(hue_med, 1),
            buildings_hue_off_share=None if hue_bad is None else round(hue_bad, 3),
        )
        fails = []
        if res["shift_px"] > th.get("max_shift_px", 1.0):
            fails.append("position")
        if res["zoom_pct"] > th.get("max_zoom_pct", 0.2):
            fails.append("zoom")
        if recall < th.get("min_depth_edge_recall", 0.87):
            fails.append("structure")
        if water_out > th.get("max_water_outside", 0.005):
            fails.append("water")
        if flat < th.get("min_flat_share", 0.45):
            fails.append("photo-copy")
        if hue_bad is not None and hue_bad > th.get("max_buildings_hue_off", 0.15):
            fails.append("colour")
        res["fails"] = fails
        res["accepted"] = not fails
        if f.name.startswith("input"):  # the render itself: calibration reference, no verdict
            res["reference"] = True
        rows.append(res)

    if rows:
        write_json(d / sub / "checks.json", rows)
    return rows


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tile")
    ap.add_argument("--area", help="lattice frames: drawings in <frame>/teacher/")
    ap.add_argument("--selection", help="frames from out/<area>/selections/NAME.json")
    ap.add_argument("--projection", default="dimetric")
    ap.add_argument("--glob", default=None, help="default: *teacher*.png (tile), *.png (frames)")
    args = ap.parse_args()
    cfg = load_config()
    th = cfg.get("checks", {})
    if args.area:
        base = cfg["paths"]["out"] / args.area
        sel = json.loads((base / "selections" / f"{args.selection}.json").read_text())
        jobs = [
            (base / f"{args.projection}_az{int(fr['az']):03d}" / "frames" / fr["id"], "teacher")
            for fr in sel["selected"]
        ]
        pattern = args.glob or "*.png"
    else:
        jobs = [(cfg["paths"]["out"] / args.tile / args.projection, "stylized")]
        pattern = args.glob or "*teacher*.png"
    rows = []
    for d, sub in jobs:
        for r in check_dir(d, sub, pattern, th):
            r["frame"] = f"{d.parent.parent.name[-5:]}/{d.name}" if args.area else args.tile
            rows.append(r)
    if args.area:
        write_json(base / "selections" / f"{args.selection}_checks.json", rows)
    hdr = f"{'frame':18s} {'output':34s} {'shift':>6s} {'zoom%':>6s} {'recall':>7s} {'invent':>7s} {'water':>7s} {'flat':>6s} {'hue':>6s}  result"
    print(hdr)
    for r in rows:
        print(
            f"{r['frame'][:18]:18s} {r['output'][:34]:34s} {r['shift_px']:6.2f} {r['zoom_pct']:6.3f} {r['depth_edge_recall']:7.3f} "
            f"{r['invented_edges']:7.3f} {r['water_colour_outside_water']:7.4f} {r['flat_share']:6.3f} "
            f"{(r['building_hue_median_deg'] if r['building_hue_median_deg'] is not None else float('nan')):6.1f}  "
            f"{'(reference: the render itself)' if r.get('reference') else 'OK' if r['accepted'] else 'REJECT: ' + ', '.join(r['fails'])}"
        )


if __name__ == "__main__":
    main()
