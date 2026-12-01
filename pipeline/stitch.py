"""Phase 1 – stitch the frames of one direction into a map, tile pyramid and viewer.

    python pipeline/stitch.py --area wollishofen --azimuth 36 [--no-tiles]

* Mosaic: every pixel comes from the frame whose centre is nearest (frames are painted
  whole first, then their centre crops of `stride_px` over them), so no pixel is taken
  from a frame's outer half-overlap. Passes: colour, class mask, class ids, building ids,
  edges, and depth_m.tif (float32, metres behind the lattice plane, NaN = nothing; from
  render_depth_cm + depth_base_m; the per-frame normalised depth is skipped).
* Output: out/<area>/dimetric_az<AAA>/mosaic/<pass>.png, mosaic.json (lattice pixel
  window of the mosaic), buildings.json (global building ids with EGID, pixel count and
  bbox in lattice pixels), preview.jpg.
* Tiles: out/<area>/dimetric_az<AAA>/tiles/{colour,mask}/{z}/{x}/{y}.webp, XYZ for
  Leaflet CRS.Simple. Zoom `render.tiles.native_zoom` = lattice pixels; tile (z, x, y)
  covers lattice pixels [x, x+1) * size * 2^(native-z), so tiles are aligned to the
  global lattice and stay valid for bigger areas. Empty tiles are not written.
* Viewer: out/<area>/viewer.html with a direction and layer switcher (all stitched
  directions of the area).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import load_config, write_json  # noqa: E402

Image.MAX_IMAGE_PIXELS = None  # mosaics of the whole city are large

PASSES = {  # frame file -> mosaic file
    "render_color.png": "colour.png",
    "render_mask.png": "mask.png",
    "render_mask_ids.png": "mask_ids.png",
    "render_building_ids.png": "building_ids.png",
    "render_edges.png": "edges.png",
    "render_depth_cm.png": "depth_m.tif",
}
EMPTY = {"render_edges.png": 255, "render_depth_cm.png": np.nan}  # default fill 0


def load_pass(frame_dir: Path, name: str) -> np.ndarray:
    """One pass of a frame; depth becomes float32 metres behind the lattice plane."""
    a = np.asarray(Image.open(frame_dir / name))
    if name != "render_depth_cm.png":
        return a
    fj = json.loads((frame_dir / "frame.json").read_text())
    if "depth_base_m" not in fj:
        raise SystemExit(f"{frame_dir.name}: old depth encoding – re-render the frame")
    return depth_metres(a, fj["depth_base_m"], fj["depth_step_m"])


def depth_metres(v: np.ndarray, base: float, step: float) -> np.ndarray:
    """render_depth_cm values -> metres behind the lattice plane (NaN where 0)."""
    return np.where(v > 0, base + v.astype(np.float64) * step, np.nan).astype(np.float32)


# --------------------------------------------------------------------------- mosaic
def mosaic_window(windows: list[list[int]]) -> list[int]:
    """Union [x0, y0, x1, y1] of frame windows (lattice pixels)."""
    w = np.asarray(windows)
    return [int(w[:, 0].min()), int(w[:, 1].min()), int(w[:, 2].max()), int(w[:, 3].max())]


def paint_plan(windows: list[list[int]], frame_px: int, stride_px: int) -> list[tuple]:
    """Paint operations (frame index, src slice box, dst lattice box), whole frames
    first, then the centre crops: each pixel ends up from the nearest frame centre."""
    m = (frame_px - stride_px) // 2
    ops = [(i, (0, 0, frame_px, frame_px), tuple(w)) for i, w in enumerate(windows)]
    for i, (x0, y0, x1, y1) in enumerate(windows):
        ops.append((i, (m, m, frame_px - m, frame_px - m), (x0 + m, y0 + m, x1 - m, y1 - m)))
    return ops


def stitch(frames: list[dict], fdir: Path, frame_px: int, stride_px: int, name: str):
    """Mosaic of one pass; returns (array, window)."""
    win = mosaic_window([f["window_px"] for f in frames])
    probe = load_pass(fdir / frames[0]["id"], name)
    shape = (win[3] - win[1], win[2] - win[0]) + probe.shape[2:]
    out = np.full(shape, EMPTY.get(name, 0), probe.dtype)
    cache: dict[int, np.ndarray] = {}
    for i, (sx0, sy0, sx1, sy1), (dx0, dy0, dx1, dy1) in paint_plan(
        [f["window_px"] for f in frames], frame_px, stride_px
    ):
        if i not in cache:
            cache.clear()  # ops for one frame are not adjacent; keep memory flat
            cache[i] = load_pass(fdir / frames[i]["id"], name)
        out[dy0 - win[1] : dy1 - win[1], dx0 - win[0] : dx1 - win[0]] = cache[i][sy0:sy1, sx0:sx1]
    return out, win


def building_stats(bids: np.ndarray, x0: int, y0: int) -> list[dict]:
    """Pixel count and bbox (lattice pixels) per building id of a 24-bit id image."""
    flat = bids.ravel()
    sel = np.flatnonzero(flat)
    if not sel.size:
        return []
    order = sel[np.argsort(flat[sel], kind="stable")]
    ids = flat[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
    rows, cols = np.divmod(order, bids.shape[1])
    counts = np.diff(np.r_[starts, ids.size])
    res = []
    for k, s, n in zip(ids[starts], starts, counts):
        r, c = rows[s : s + n], cols[s : s + n]
        res.append(
            dict(
                id=int(k),
                pixels=int(n),
                bbox_px=[
                    int(c.min()) + x0,
                    int(r.min()) + y0,
                    int(c.max()) + 1 + x0,
                    int(r.max()) + 1 + y0,
                ],
            )
        )
    return res


# --------------------------------------------------------------------------- pyramid
def tile_range(lo: int, hi: int, size: int) -> range:
    """Indices of the tiles of `size` that overlap the pixel interval [lo, hi)."""
    return range(lo // size, -(-hi // size))


def pad_to_grid(a: np.ndarray, x0: int, y0: int, g: int, fill=0):
    """Pad `a` (origin x0, y0) so origin and far edge are multiples of g."""
    nx0, ny0 = (x0 // g) * g, (y0 // g) * g
    nx1 = -(-(x0 + a.shape[1]) // g) * g
    ny1 = -(-(y0 + a.shape[0]) // g) * g
    pad = [(y0 - ny0, ny1 - y0 - a.shape[0]), (x0 - nx0, nx1 - x0 - a.shape[1])]
    pad += [(0, 0)] * (a.ndim - 2)
    return np.pad(a, pad, constant_values=fill), nx0, ny0


def half_rgba(a: np.ndarray) -> np.ndarray:
    """2×2 box downsample of RGBA uint8 with premultiplied alpha (no dark fringes).
    Height and width must be even."""
    f = a.astype(np.float32)
    f[..., :3] *= f[..., 3:4] / 255.0
    f = f.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, 4).mean((1, 3))
    alpha = f[..., 3:4]
    f[..., :3] = np.where(alpha > 0, f[..., :3] * 255.0 / np.maximum(alpha, 1e-6), 0)
    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


def half_nearest(a: np.ndarray) -> np.ndarray:
    """2×2 downsample keeping the top-left pixel (class colours stay exact)."""
    return a[::2, ::2]


def write_pyramid(a, x0, y0, out: Path, size: int, native: int, half, save) -> int:
    """Write XYZ tiles z = native..0 of image `a` placed at lattice pixel (x0, y0)."""
    n = 0
    for z in range(native, -1, -1):
        a, x0, y0 = pad_to_grid(a, x0, y0, size)
        for ty in tile_range(y0, y0 + a.shape[0], size):
            for tx in tile_range(x0, x0 + a.shape[1], size):
                t = a[
                    ty * size - y0 : (ty + 1) * size - y0,
                    tx * size - x0 : (tx + 1) * size - x0,
                ]
                if not (t[..., 3] if t.ndim == 3 and t.shape[2] == 4 else t).any():
                    continue  # empty tile: Leaflet shows the background
                p = out / str(z) / str(tx) / f"{ty}.webp"
                p.parent.mkdir(parents=True, exist_ok=True)
                save(Image.fromarray(t), p)
                n += 1
        if z:
            a, x0, y0 = pad_to_grid(a, x0, y0, 2)
            a, x0, y0 = half(a), x0 // 2, y0 // 2
    return n


# --------------------------------------------------------------------------- viewer
def write_viewer(area_out: Path, area: str, tiles_cfg: dict) -> Path:
    dirs = []
    for m in sorted(area_out.glob("dimetric_az*/mosaic/mosaic.json")):
        info = json.loads(m.read_text())
        if (m.parent.parent / "tiles").exists():
            dirs.append(
                dict(
                    azimuth=info["azimuth_deg"],
                    path=m.parent.parent.name + "/tiles",
                    window=info["window_px"],
                )
            )
    tpl = (Path(__file__).parent / "viewer.html").read_text(encoding="utf-8")
    cfg = dict(area=area, size=tiles_cfg["size_px"], native=tiles_cfg["native_zoom"], dirs=dirs)
    html = tpl.replace("/*CONFIG*/{}", json.dumps(cfg)).replace("{{AREA}}", area)
    path = area_out / "viewer.html"
    path.write_text(html, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config")
    ap.add_argument("--area", help="area key in config.yaml (default: areas.default)")
    ap.add_argument("--azimuth", type=float, help="direction (default: first of directions_deg)")
    ap.add_argument("--no-tiles", action="store_true", help="mosaic only")
    args = ap.parse_args()

    from build_scene import log

    cfg = load_config(args.config)
    name = args.area or cfg["areas"]["default"]
    az = args.azimuth if args.azimuth is not None else cfg["render"]["directions_deg"][0]
    base = cfg["paths"]["out"] / name / f"dimetric_az{az:03.0f}"
    lat = json.loads((base / "lattice.json").read_text())
    fdir = base / "frames"
    frames = [f for f in lat["frames"] if (fdir / f["id"] / "frame.json").exists()]
    missing = len(lat["frames"]) - len(frames)
    if not frames:
        raise SystemExit(f"no rendered frames in {fdir}")
    if missing:
        log(f"WARNING: {missing} of {len(lat['frames'])} frames not rendered – map has holes")
    fp, st = lat["frame_px"], lat["stride_px"]
    mdir = base / "mosaic"
    mdir.mkdir(parents=True, exist_ok=True)

    arrays = {}
    for src, dst in PASSES.items():
        a, win = stitch(frames, fdir, fp, st, src)
        if dst.endswith(".tif"):
            Image.fromarray(a).save(mdir / dst, compression="tiff_deflate")
        else:
            Image.fromarray(a).save(mdir / dst)
        arrays[dst] = a
        log(f"{dst}: {a.shape[1]} x {a.shape[0]} px")

    code = arrays["building_ids.png"].astype(np.int64)
    bids = (code[..., 0] << 16) | (code[..., 1] << 8) | code[..., 2]
    reg = {
        b["id"]: b
        for b in json.loads((cfg["paths"]["work"] / "areas" / name / "buildings.json").read_text())
    }
    stats = building_stats(bids, win[0], win[1])
    for s in stats:
        b = reg.get(s["id"], {})
        s.update(egid=b.get("egid"), kind=b.get("kind"), height_m=b.get("height_m"))
    stats.sort(key=lambda s: (-s["pixels"], s["id"]))
    write_json(mdir / "buildings.json", stats)
    colour = arrays["colour.png"]
    write_json(
        mdir / "mosaic.json",
        dict(
            area=name,
            azimuth_deg=lat["azimuth_deg"],
            elevation_deg=lat["elevation_deg"],
            metres_per_pixel=lat["metres_per_pixel"],
            lattice_origin_lv95=lat["lattice_origin_lv95"],
            window_px=win,
            frames=len(frames),
            frames_missing=missing,
            visible_fraction=round(float((colour[..., 3] > 127).mean()), 4),
            buildings=len(stats),
        ),
    )
    prev = Image.fromarray(colour)
    prev.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    bg = Image.new("RGB", prev.size, (235, 235, 230))
    bg.paste(prev, mask=prev.getchannel("A"))
    bg.save(mdir / "preview.jpg", quality=88)
    log(f"{len(stats)} buildings visible -> {mdir}")
    if args.no_tiles:
        return

    tc = cfg["render"]["tiles"]
    size, native, q = tc["size_px"], tc["native_zoom"], tc["webp_quality"]
    tdir = base / "tiles"
    n = write_pyramid(
        colour,
        win[0],
        win[1],
        tdir / "colour",
        size,
        native,
        half_rgba,
        lambda im, p: im.save(p, "WEBP", quality=q, method=4),
    )
    mask = np.dstack([arrays["mask.png"], np.where(colour[..., 3] > 127, 255, 0)]).astype(np.uint8)
    n += write_pyramid(
        mask,
        win[0],
        win[1],
        tdir / "mask",
        size,
        native,
        half_nearest,
        lambda im, p: im.save(p, "WEBP", lossless=True),
    )
    log(f"{n} tiles -> {tdir}")
    log(f"viewer -> {write_viewer(base.parent, name, tc)}")


if __name__ == "__main__":
    main()
