"""Automatic checks for teacher drawings (ROADMAP Phase 2).

    python pipeline/checks.py --selection teacher_choice [--glob '*.png']
    python pipeline/checks.py --tile zh_wollishofen [--glob 'openai_teacher_*.png']

Each drawing is compared with its own render data (colour, depth in cm, class mask,
building-ID mask). All measures are taken relative to the render, so a check means the
same in a lake frame and in a dense quarter. Thresholds: config.yaml `checks`
(calibrated with checks_selftest.py).

* position: global shift of the drawing (phase correlation of colour-edge maps,
  sub-pixel); only if the render has enough edges (`min_edge_share`, not on open
  water), otherwise position, zoom and structure are skipped. Shifts up to `max_correctable_shift_px` are undone (the teacher shifts
  by 1-2 px systematically) and the aligned drawing is saved to <dir>/aligned/; the
  residual must be <= `max_shift_px`. zoom: shift measured per quadrant, <= `max_zoom_pct`.
* structure: silhouette edges of the render (depth jumps >= `depth_jump_m` and
  building outlines) that have a drawn colour edge within 2 px, as a ratio to the same
  recall measured on the render itself (`min_recall_ratio`).
* buildings missing: per building with a clear outline in the render, the outline
  recall in the drawing; a building counts as missing below `building_min_recall`.
  Fail if the missing buildings cover > `max_missing_building_share` of building pixels.
* invented: per 64 px cell, share of drawn-edge pixels minus the render's own share;
  the worst cell (`max_invented_cell`) – an added block is a cell full of new outlines.
* water: water-coloured pixels where the render has neither water nor water colour,
  worst 96 px cell (`max_water_invented`; scattered blue roofs stay low, a painted
  pond does not), and water-class pixels that lost their water colour
  (`max_water_lost`; class mask only, so a grey-brown river must be drawn as water).
* trees: share of vegetation pixels that are green in the render (not at water) and
  drawn green (`min_vegetation_green`); extra green on buildings/roofs away from trees
  (`green_elsewhere`) is reported, judged only if `max_green_elsewhere` is set (off:
  mint and grey-green roofs are drawn mint; building colour is the hue check's job).
* photo-copy: correlation of fine detail (high-pass) between render and drawing; a
  filtered photo keeps the render's texture, a redrawing does not (`max_detail_corr`).
* colour: per building part (wall / roof of one building), the drawing keeps the hue
  (<= `max_building_hue_deg`) or, for grey parts, stays unsaturated; fail if more than
  `max_buildings_hue_off` of the parts change colour.
* text: not checked yet (needs OCR; tesseract install needs approval).
Writes <dir>/checks.json (and selections/<name>_checks.json) and prints a table.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from common import load_config, write_json  # noqa: E402
from model_input import hsv, water_coloured  # noqa: E402,F401
from select_frames import frame_dir, frame_label, load_selection  # noqa: E402

WATER, VEG, ROAD, BUILDING, ROOF, GROUND = 3, 4, 2, 5, 6, 1

DEFAULTS = {
    "max_correctable_shift_px": 4.0,
    "max_shift_px": 1.0,
    "max_zoom_pct": 0.2,
    "zoom_min_peak": 0.017,  # quadrant correlation peak; unrelated texture <= ~0.015
    "zoom_max_quadrant_dev_px": 12,  # vs the frame shift; 12 px = ~4.7 % zoom
    "depth_jump_m": 2.0,
    "edge_min": 40.0,
    "min_edge_share": 0.02,
    "min_recall_ratio": 0.7,
    "building_min_px": 300,
    "building_min_recall": 0.25,
    "max_missing_building_share": 0.05,
    "max_invented_cell": 0.5,
    "max_water_invented": 0.003,
    "max_water_lost": 0.3,
    "min_vegetation_green": 0.7,
    "max_green_elsewhere": None,
    "max_detail_corr": 0.5,
    "max_building_hue_deg": 40,
    "max_buildings_hue_off": 0.15,
}


# ---------------------------------------------------------------- pure helpers
def colour_edges(rgb: np.ndarray, blur: float = 0.7) -> np.ndarray:
    """Max over R, G, B of the Sobel gradient magnitude (colour edges, 0..~1000)."""
    out = np.zeros(rgb.shape[:2])
    for c in range(3):
        g = ndimage.gaussian_filter(rgb[..., c].astype(float), blur)
        out = np.maximum(out, np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1)))
    return out


def phase_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Sub-pixel shift (dy, dx) of b relative to a via phase correlation."""
    dy, dx, _ = phase_shift_peak(a, b)
    return dy, dx


def phase_shift_peak(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """(dy, dx, peak): the correlation peak height says how trustworthy the shift is
    (~0.02-0.1 for matching structure, <= ~0.015 for unrelated texture)."""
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
    return float(dy), float(dx), float(c[y, x])


def shift_and_zoom(
    ref: np.ndarray, img: np.ndarray, min_peak: float = 0.0, max_dev_px: float = np.inf
) -> tuple[float, float, float]:
    """(dy, dx, zoom) of img against ref (edge maps); zoom from the four quadrants.

    A quadrant counts only if its correlation peak is >= min_peak and its shift is within
    max_dev_px of the whole-frame shift: forest or lake texture has no common edges and
    gives random quadrant shifts. Zoom 0 if no pair of quadrants is usable."""
    dy, dx = phase_shift(ref, img)
    h, w = ref.shape
    q = {}
    for name, (ys, xs) in {
        "tl": (slice(0, h // 2), slice(0, w // 2)),
        "tr": (slice(0, h // 2), slice(w // 2, w)),
        "bl": (slice(h // 2, h), slice(0, w // 2)),
        "br": (slice(h // 2, h), slice(w // 2, w)),
    }.items():
        qy, qx, peak = phase_shift_peak(ref[ys, xs], img[ys, xs])
        if peak >= min_peak and np.hypot(qy - dy, qx - dx) <= max_dev_px:
            q[name] = (qy, qx)

    def pairs(axis, couples, size):
        d = [q[b][axis] - q[a][axis] for a, b in couples if a in q and b in q]
        return float(np.mean(d)) / (size / 2) if d else 0.0

    zoom_x = pairs(1, (("tl", "tr"), ("bl", "br")), w)
    zoom_y = pairs(0, (("tl", "bl"), ("tr", "br")), h)
    zoom = zoom_x if abs(zoom_x) > abs(zoom_y) else zoom_y
    return dy, dx, float(zoom)


def unshift(rgb: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Move the drawing back by (dy, dx) (bilinear, edge pixels repeated)."""
    out = np.empty_like(rgb, dtype=float)
    for c in range(rgb.shape[2]):
        out[..., c] = ndimage.shift(rgb[..., c].astype(float), (-dy, -dx), order=1, mode="nearest")
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def green(h: np.ndarray) -> np.ndarray:
    return (h[..., 0] >= 55) & (h[..., 0] <= 165) & (h[..., 1] >= 0.2) & (h[..., 2] >= 0.08)


def silhouettes(depth_m: np.ndarray, bids: np.ndarray, jump_m: float) -> np.ndarray:
    """Pixels on a depth jump (>= jump_m to a 4-neighbour) or on a building outline."""
    e = np.zeros(depth_m.shape, bool)
    for ax in (0, 1):
        dz = np.abs(np.diff(depth_m, axis=ax))
        bd = np.diff(bids, axis=ax) != 0
        j = (dz >= jump_m) | bd
        sl_a = [slice(None)] * 2
        sl_b = [slice(None)] * 2
        sl_a[ax] = slice(0, -1)
        sl_b[ax] = slice(1, None)
        e[tuple(sl_a)] |= j
        e[tuple(sl_b)] |= j
    return e


def near(mask: np.ndarray, radius: float) -> np.ndarray:
    """Pixels within `radius` of a True pixel of mask."""
    if not mask.any():
        return np.zeros_like(mask)
    return ndimage.distance_transform_edt(~mask) <= radius


def building_recall(
    outline: np.ndarray, drawn_near: np.ndarray, bids: np.ndarray, min_px: int
) -> dict[int, tuple[float, int]]:
    """Per building with >= min_px pixels: (share of its outline pixels near a drawn
    edge, building pixel count)."""
    ids, counts = np.unique(bids[bids > 0], return_counts=True)
    big = ids[counts >= min_px]
    if not len(big):
        return {}
    px = dict(zip(ids.tolist(), counts.tolist(), strict=True))
    on = outline & np.isin(bids, big)
    lab = bids[on]
    hit = drawn_near[on]
    tot = np.bincount(np.searchsorted(big, lab), minlength=len(big))
    got = np.bincount(np.searchsorted(big, lab), weights=hit, minlength=len(big))
    return {int(b): (float(got[i] / tot[i]), px[int(b)]) for i, b in enumerate(big) if tot[i] >= 20}


def cell_density_excess(a: np.ndarray, b: np.ndarray, base: np.ndarray, cell: int = 64) -> float:
    """Largest (share of a) - (share of b) over cell x cell blocks (half-cell steps),
    counted over the base pixels of each block (blocks with < half base are skipped)."""
    h, w = base.shape
    best = 0.0
    for y in range(0, h - cell + 1, cell // 2):
        for x in range(0, w - cell + 1, cell // 2):
            m = base[y : y + cell, x : x + cell]
            n = int(m.sum())
            if n < cell * cell // 2:
                continue
            da = a[y : y + cell, x : x + cell][m].sum() / n
            db = b[y : y + cell, x : x + cell][m].sum() / n
            best = max(best, float(da - db))
    return best


def detail_corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray, sigma: float = 1.5) -> float:
    """Correlation of the high-pass (fine texture) of two grey images inside mask."""

    def hp(x):
        x = x.astype(float)
        return x - ndimage.gaussian_filter(x, sigma)

    ha, hb = hp(a)[mask], hp(b)[mask]
    if ha.size < 100 or ha.std() == 0 or hb.std() == 0:
        return 0.0
    return float(np.corrcoef(ha, hb)[0, 1])


def part_colour_off(
    r_hsv: np.ndarray, d_hsv: np.ndarray, bids: np.ndarray, ids: np.ndarray, th: dict
) -> tuple[float | None, float | None]:
    """(median hue difference of saturated parts, share of parts whose colour changed).
    A part is the wall or roof of one building (>= 100 px). Saturated parts (render
    sat >= 0.15) change if the hue moves > max_building_hue_deg; grey parts change if
    the drawing makes them clearly coloured (sat >= 0.4)."""
    key = bids.astype(np.int64) * 8 + ids
    sel = (bids > 0) & ((ids == BUILDING) | (ids == ROOF))
    parts, inv, counts = np.unique(key[sel], return_inverse=True, return_counts=True)
    if not len(parts):
        return None, None

    def mean_rgb_hsv(h):
        # circular mean of hue weighted by saturation, mean sat
        ang = np.deg2rad(h[sel][:, 0])
        w = h[sel][:, 1]
        sx = np.bincount(inv, weights=np.cos(ang) * w)
        sy = np.bincount(inv, weights=np.sin(ang) * w)
        sat = np.bincount(inv, weights=w) / counts
        return np.rad2deg(np.arctan2(sy, sx)) % 360, sat

    hr, sr = mean_rgb_hsv(r_hsv)
    hd, sd = mean_rgb_hsv(d_hsv)
    ok = counts >= 100
    dh = np.abs(hr - hd)
    dh = np.minimum(dh, 360 - dh)
    satd = ok & (sr >= 0.15)
    grey = ok & (sr < 0.15)
    off = (satd & (dh > th["max_building_hue_deg"])) | (grey & (sd >= 0.4))
    n = int(ok.sum())
    if n == 0:
        return None, None
    return (float(np.median(dh[satd])) if satd.any() else None), float(off.sum() / n)


# ---------------------------------------------------------------- per render dir
class RenderData:
    def __init__(self, d: Path, th: dict):
        rgba = np.asarray(Image.open(d / "render_color.png").convert("RGBA"))
        self.valid = rgba[..., 3] > 127
        self.inner = ndimage.binary_erosion(self.valid, iterations=6)
        self.rgb = rgba[..., :3].copy()
        self.ids = np.asarray(Image.open(d / "render_mask_ids.png"))
        code = np.asarray(Image.open(d / "render_building_ids.png").convert("RGB")).astype(np.int64)
        self.bids = (code[..., 0] << 16) | (code[..., 1] << 8) | code[..., 2]
        if (d / "render_depth_cm.png").exists():
            meta = json.loads((d / "frame.json").read_text())
            raw = np.asarray(Image.open(d / "render_depth_cm.png")).astype(float)
            self.depth = np.where(raw > 0, raw * meta.get("depth_step_m", 0.05), 1e6)
        else:  # single tiles: 16-bit normalised depth, jumps only roughly in metres
            self.depth = np.asarray(Image.open(d / "render_depth16.png")).astype(float) / 10
        self.hsv = hsv(self.rgb)
        # soft mask for registration: a hard cut at the same place in both images
        # would pull the correlation peak to zero shift
        self.soft = ndimage.gaussian_filter(self.inner.astype(float), 12)
        self.edges = colour_edges(self.rgb)
        self.sil = silhouettes(self.depth, self.bids, th["depth_jump_m"]) & self.inner
        self.outline = silhouettes(np.zeros_like(self.depth), self.bids, 1.0) & self.inner
        self.drawn_self = self.edges > th["edge_min"]
        self.self_near = near(self.drawn_self, 2)
        # enough structure to measure shift and zoom?
        self.measurable = (
            bool(self.inner.any())
            and float(self.drawn_self[self.inner].mean()) >= th["min_edge_share"]
        )
        self.recall_self = float(self.self_near[self.sil].mean()) if self.sil.any() else None
        self.bld_self = building_recall(
            self.outline, self.self_near, self.bids * self.inner, th["building_min_px"]
        )
        self.water_c = water_coloured(self.hsv)
        self.green_c = green(self.hsv)


def check_drawing(rd: RenderData, out: np.ndarray, th: dict) -> tuple[dict, np.ndarray]:
    """Metrics and failed checks of one drawing (RGB, render size); also returns the
    aligned drawing."""
    inner = rd.inner
    o_edges = colour_edges(out)
    if rd.measurable:
        dy, dx, zoom = shift_and_zoom(
            rd.edges * rd.soft,
            o_edges * rd.soft,
            th["zoom_min_peak"],
            th["zoom_max_quadrant_dev_px"],
        )
    else:  # e.g. open lake: nothing to register against
        dy, dx, zoom = 0.0, 0.0, 0.0
    shift = float(np.hypot(dy, dx))
    if rd.measurable and 0.05 < shift <= th["max_correctable_shift_px"]:
        out = unshift(out, dy, dx)
        o_edges = colour_edges(out)
        rdy, rdx, _ = shift_and_zoom(rd.edges * rd.soft, o_edges * rd.soft)
        residual = float(np.hypot(rdy, rdx))
    else:
        residual = shift
    drawn = o_edges > th["edge_min"]
    drawn_near = near(drawn, 2)

    recall = float(drawn_near[rd.sil].mean()) if rd.sil.any() else None
    ratio = recall / rd.recall_self if recall is not None and rd.recall_self else None

    bld = building_recall(rd.outline, drawn_near, rd.bids * inner, th["building_min_px"])
    judged = [b for b, (r, _) in rd.bld_self.items() if r >= 0.6 and b in bld]
    tot_px = sum(rd.bld_self[b][1] for b in judged)
    miss = [b for b in judged if bld[b][0] < th["building_min_recall"]]
    missing_share = sum(rd.bld_self[b][1] for b in miss) / tot_px if tot_px else 0.0

    invented_cell = cell_density_excess(drawn, rd.drawn_self, inner)

    o_hsv = hsv(out)
    o_water = water_coloured(o_hsv)
    water_cls = rd.ids == WATER
    no_water = inner & ~near(water_cls | rd.water_c, 4)
    water_inv = cell_density_excess(o_water & no_water, np.zeros_like(no_water), no_water, 96)
    # the class mask is the truth: rivers look grey-brown in the mesh texture, but must
    # still be drawn as water
    wcore = ndimage.binary_erosion(water_cls, iterations=4) & inner
    water_lost = float((~o_water[wcore]).mean()) if wcore.sum() >= 500 else None

    # only vegetation that looks green in the render: the class also marks lake-bed weed
    # and mesh specks on open water, which are rightly drawn as water
    veg = inner & (rd.ids == VEG) & rd.green_c & ~near(water_cls, 6)
    o_green = green(o_hsv)
    veg_green = float(o_green[veg].mean()) if veg.sum() >= 500 else None
    # roads are left out: forest paths lie under the canopy; so are roofs next to trees
    other = inner & np.isin(rd.ids, (BUILDING, ROOF)) & ~near(rd.ids == VEG, 6)
    green_else = (
        float(max(o_green[other].mean() - rd.green_c[other].mean(), 0.0))
        if other.sum() >= 5000
        else None
    )

    land = inner & (rd.ids != WATER)
    g_r = np.asarray(Image.fromarray(rd.rgb).convert("L"))
    g_o = np.asarray(Image.fromarray(out).convert("L"))
    dcorr = detail_corr(g_r, g_o, land)

    hue_med, hue_off = part_colour_off(rd.hsv, o_hsv, rd.bids * inner, rd.ids, th)

    res = dict(
        measurable=rd.measurable,
        shift_px=round(shift, 2),
        dx=round(dx, 2),
        dy=round(dy, 2),
        residual_shift_px=round(residual, 2),
        zoom_pct=round(100 * abs(zoom), 3),
        recall=None if recall is None else round(recall, 3),
        recall_ratio=None if ratio is None else round(ratio, 3),
        buildings_judged=len(judged),
        buildings_missing=len(miss),
        missing_building_share=round(missing_share, 4),
        invented_cell=round(invented_cell, 3),
        water_invented=round(water_inv, 5),
        water_lost=None if water_lost is None else round(water_lost, 3),
        vegetation_green=None if veg_green is None else round(veg_green, 3),
        green_elsewhere=None if green_else is None else round(green_else, 3),
        detail_corr=round(dcorr, 3),
        building_hue_median_deg=None if hue_med is None else round(hue_med, 1),
        buildings_hue_off_share=None if hue_off is None else round(hue_off, 3),
    )
    res["fails"] = failed_checks(res, th)
    res["accepted"] = not res["fails"]
    return res, out


def failed_checks(r: dict, th: dict) -> list[str]:
    f = []
    if (
        r["shift_px"] > th["max_correctable_shift_px"]
        or r["residual_shift_px"] > th["max_shift_px"]
    ):
        f.append("position")
    if r["zoom_pct"] > th["max_zoom_pct"]:
        f.append("zoom")
    if (
        r["measurable"]
        and r["recall_ratio"] is not None
        and r["recall_ratio"] < th["min_recall_ratio"]
    ):
        f.append("structure")
    if r["missing_building_share"] > th["max_missing_building_share"]:
        f.append("missing")
    if r["invented_cell"] > th["max_invented_cell"]:
        f.append("invented")
    if r["water_invented"] > th["max_water_invented"] or (
        r["water_lost"] is not None and r["water_lost"] > th["max_water_lost"]
    ):
        f.append("water")
    if (
        r["vegetation_green"] is not None and r["vegetation_green"] < th["min_vegetation_green"]
    ) or (
        th["max_green_elsewhere"] is not None
        and r["green_elsewhere"] is not None
        and r["green_elsewhere"] > th["max_green_elsewhere"]
    ):
        f.append("trees")
    if r["detail_corr"] > th["max_detail_corr"]:
        f.append("photo-copy")
    if (
        r["buildings_hue_off_share"] is not None
        and r["buildings_hue_off_share"] > th["max_buildings_hue_off"]
    ):
        f.append("colour")
    return f


def load_drawing(path: Path, size: tuple[int, int]) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if im.size != size:
        im = im.resize(size, Image.LANCZOS)
    return np.asarray(im)


def check_dir(d: Path, sub: str, pattern: str, th: dict, save_aligned: bool = True) -> list[dict]:
    """Check every drawing d/sub/<pattern> against the render in d; writes checks.json.
    The render's own input image (input*.png) is listed as reference without verdict."""
    files = sorted((d / sub).glob(pattern))
    if not files:
        return []
    rd = RenderData(d, th)
    size = rd.rgb.shape[1::-1]
    ref = [f for f in files if f.name.startswith("input")]
    files = ref[:1] + [f for f in files if not f.name.startswith("input")]
    rows = []
    for f in files:
        res, aligned = check_drawing(rd, load_drawing(f, size), th)
        res = {"output": f.name, **res}
        if f.name.startswith("input"):
            res["reference"] = True
        elif save_aligned and res["accepted"]:
            (d / sub / "aligned").mkdir(exist_ok=True)
            Image.fromarray(aligned).save(d / sub / "aligned" / f.name)
        rows.append(res)
    write_json(d / sub / "checks.json", rows)
    return rows


def thresholds(cfg: dict) -> dict:
    return {**DEFAULTS, **(cfg.get("checks") or {})}


def print_table(rows: list[dict]) -> None:
    def fmt(v, spec):
        return format(v, spec) if v is not None else " " * (int(spec.split(".")[0]) - 1) + "-"

    print(
        f"{'frame':32s} {'output':28s} {'shift':>5s} {'resid':>5s} {'zoom%':>5s} {'rec/r':>5s} "
        f"{'miss':>5s} {'inv':>5s} {'w_inv':>6s} {'w_lost':>6s} {'vegG':>5s} {'grnX':>5s} "
        f"{'dcorr':>5s} {'hueX':>5s}  result"
    )
    for r in rows:
        verdict = (
            "(reference: the render itself)"
            if r.get("reference")
            else "OK" if r["accepted"] else "REJECT: " + ", ".join(r["fails"])
        )
        print(
            f"{r.get('frame', '')[:32]:32s} {r['output'][:28]:28s} {r['shift_px']:5.2f} "
            f"{r['residual_shift_px']:5.2f} {r['zoom_pct']:5.2f} {fmt(r['recall_ratio'], '5.2f')} "
            f"{r['missing_building_share']:5.3f} {r['invented_cell']:5.2f} "
            f"{r['water_invented']:6.4f} {fmt(r['water_lost'], '6.2f')} "
            f"{fmt(r['vegetation_green'], '5.2f')} {fmt(r['green_elsewhere'], '5.2f')} "
            f"{r['detail_corr']:5.2f} {fmt(r['buildings_hue_off_share'], '5.2f')}  {verdict}"
        )


def selection_dirs(cfg: dict, selection: str, projection: str) -> list[Path]:
    out_root = cfg["paths"]["out"]
    return [frame_dir(out_root, fr, projection) for fr in load_selection(out_root, selection)]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tile")
    ap.add_argument("--selection", help="frames of out/selections/NAME.json (<frame>/teacher/)")
    ap.add_argument("--projection", default="dimetric")
    ap.add_argument("--glob", default=None, help="default: *teacher*.png (tile), *.png (frames)")
    args = ap.parse_args()
    cfg = load_config()
    th = thresholds(cfg)
    if args.selection:
        jobs = [(d, "teacher") for d in selection_dirs(cfg, args.selection, args.projection)]
        pattern = args.glob or "*.png"
    else:
        jobs = [(cfg["paths"]["out"] / args.tile / args.projection, "stylized")]
        pattern = args.glob or "*teacher*.png"
    rows = []
    for d, sub in jobs:
        for r in check_dir(d, sub, pattern, th):
            r["frame"] = frame_label(d) if args.selection else args.tile
            rows.append(r)
    if args.selection:
        write_json(cfg["paths"]["out"] / "selections" / f"{args.selection}_checks.json", rows)
    print_table(rows)


if __name__ == "__main__":
    main()
