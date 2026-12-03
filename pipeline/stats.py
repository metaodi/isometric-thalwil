"""Phase 1 – per-direction stats of a map area: how much open ground and road each
direction shows, and how much becomes visible with several directions together.

    python pipeline/stats.py --area wollishofen [--azimuths 36 126 216 306]

* Plan side: a grid of `render.stats.cell_m` cells over the area's land polygon. Each
  cell gets the plan class of the chunk rasters (classes.png: ground, road, water,
  vegetation) at its centre; cells under a building footprint (swissBUILDINGS3D) are
  `building`. Targets are open ground (ground + road) and road alone.
* View side: every visible ground/road pixel of a stitched direction is put back into
  the world from its lattice position and depth (depth_m.tif, behind the lattice plane)
  and marks its plan cell as seen. A flat open cell gets ~4 pixels at 0.345 m/px and 30°.
* Output: out/<area>/stats.json (per direction: frames, render time, map coverage,
  share of open ground / road seen; then every combination of directions) and
  stats_road_visibility.png (road cells by number of directions that see them).
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from chunks import built_chunks  # noqa: E402
from common import load_config, write_json  # noqa: E402
from lattice import View  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
SEEN_CLASSES = (1, 2)  # visible ground and road pixels mark their plan cell as seen
BUILDING = 5


def cell_index(x, y, x0: float, y1: float, cell: float, shape) -> np.ndarray:
    """Flat index into a (rows, cols) grid whose top-left corner is (x0, y1), or -1
    for points outside it."""
    c = np.floor((np.asarray(x) - x0) / cell).astype(np.int64)
    r = np.floor((y1 - np.asarray(y)) / cell).astype(np.int64)
    ok = (c >= 0) & (c < shape[1]) & (r >= 0) & (r < shape[0])
    return np.where(ok, r * shape[1] + c, -1)


def combo_shares(seen: dict, target: np.ndarray) -> list[dict]:
    """Share of target cells seen by each combination of directions."""
    n = max(int(target.sum()), 1)
    out = []
    keys = sorted(seen)
    for k in range(1, len(keys) + 1):
        for combo in itertools.combinations(keys, k):
            s = np.zeros_like(target)
            for a in combo:
                s |= seen[a]
            out.append(dict(azimuths=list(combo), share=round(float((s & target).sum()) / n, 4)))
    return out


def plan_grid(cfg: dict, area_name: str, cell: float):
    """Land mask and plan class per cell (0 = no data) for the area's land polygon."""
    from shapely import contains_xy
    from shapely.geometry import shape

    from build_mesh_scene import building_raster
    from build_scene import CLASSES

    root = cfg["paths"]["work"] / "areas" / area_name
    fc = json.loads((root / "area.geojson").read_text())
    land = next(shape(f["geometry"]) for f in fc["features"] if f["properties"]["role"] == "land")
    bx0, by0, bx1, by1 = land.bounds
    x0, y1 = np.floor(bx0 / cell) * cell, np.ceil(by1 / cell) * cell
    cols = int(np.ceil((bx1 - x0) / cell))
    rows = int(np.ceil((y1 - by0) / cell))
    cx = x0 + (np.arange(cols) + 0.5) * cell
    cy = y1 - (np.arange(rows) + 0.5) * cell
    gx, gy = np.meshgrid(cx, cy)
    in_land = contains_xy(land, gx, gy)
    pal = np.array([CLASSES[i][1] for i in range(len(CLASSES))], np.int64)
    plan = np.zeros((rows, cols), np.uint8)
    for ch in built_chunks(root, json.loads((root / "chunks.json").read_text())["chunks"]):
        d = root / "chunks" / ch["name"]
        info = json.loads((d / "scene_info.json").read_text())
        ext, res = info["ext"], info["dem_res"]
        rgb = np.asarray(Image.open(d / "classes.png").convert("RGB")).astype(np.int64)
        cls = ((rgb[..., None, :] - pal[None, None]) ** 2).sum(-1).argmin(-1)
        sd = np.load(d / "scene_data.npz")
        bld = building_raster(sd["verts"], sd["tris"], sd["bid"], ext, res) > 0
        cx0, cy0, cx1, cy1 = ch["core"]
        sel = (gx >= cx0) & (gx < cx1) & (gy >= cy0) & (gy < cy1)
        c = np.clip(((gx[sel] - ext[0]) / res).astype(int), 0, cls.shape[1] - 1)
        r = np.clip(((ext[3] - gy[sel]) / res).astype(int), 0, cls.shape[0] - 1)
        plan[sel] = np.where(bld[r, c], BUILDING, cls[r, c])
    return in_land, plan, (x0, y1)


def seen_cells(cfg, base: Path, view: View, x0, y1, cell, shape, block_rows=512) -> np.ndarray:
    """Plan cells hit by a visible ground/road pixel of the stitched direction."""
    m = json.loads((base / "mosaic" / "mosaic.json").read_text())
    wx0, wy0 = m["window_px"][:2]
    ids = np.asarray(Image.open(base / "mosaic" / "mask_ids.png"))
    depth = np.asarray(Image.open(base / "mosaic" / "depth_m.tif"))
    seen = np.zeros(shape[0] * shape[1], bool)
    for i0 in range(0, ids.shape[0], block_rows):
        blk = ids[i0 : i0 + block_rows]
        rr, cc = np.nonzero(np.isin(blk, SEEN_CLASSES))
        dep = depth[i0 + rr, cc].astype(np.float64)
        ok = ~np.isnan(dep)
        colrow = np.c_[wx0 + cc[ok] + 0.5, wy0 + i0 + rr[ok] + 0.5]
        p = view.world_from_depth(colrow, dep[ok])
        k = cell_index(p[:, 0], p[:, 1], x0, y1, cell, shape)
        seen[k[k >= 0]] = True
    return seen.reshape(shape)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config")
    ap.add_argument("--area", help="area key in config.yaml (default: areas.default)")
    ap.add_argument("--azimuths", type=float, nargs="*", help="default: all stitched")
    args = ap.parse_args()

    from build_scene import log

    cfg = load_config(args.config)
    name = args.area or cfg["areas"]["default"]
    rc = cfg["render"]
    cell = rc["stats"]["cell_m"]
    out = cfg["paths"]["out"] / name
    azs = args.azimuths or [
        json.loads(p.read_text())["azimuth_deg"]
        for p in sorted(out.glob("dimetric_az*/mosaic/mosaic.json"))
    ]
    if not azs:
        raise SystemExit(f"no stitched direction in {out} – run stitch.py first")

    in_land, plan, (x0, y1) = plan_grid(cfg, name, cell)
    open_ground = in_land & np.isin(plan, (1, 2))
    road = in_land & (plan == 2)
    log(
        f"plan grid {plan.shape[1]}x{plan.shape[0]} cells of {cell} m: "
        f"{open_ground.sum() * cell**2 / 1e4:.1f} ha open ground, {road.sum() * cell**2 / 1e4:.1f} ha road"
    )

    el = rc["projections"]["dimetric"]["elevation_deg"]
    seen, per_dir = {}, []
    for az in azs:
        base = out / f"dimetric_az{az:03.0f}"
        view = View(az, el, rc["metres_per_pixel"], rc["lattice"]["origin_lv95"])
        s = seen_cells(cfg, base, view, x0, y1, cell, plan.shape)
        key = int(az) if float(az).is_integer() else az
        seen[key] = s
        m = json.loads((base / "mosaic" / "mosaic.json").read_text())
        lat = {f["id"] for f in json.loads((base / "lattice.json").read_text())["frames"]}
        fr = [json.loads(p.read_text()) for p in sorted((base / "frames").glob("*/frame.json"))]
        fr = [f for f in fr if f["id"] in lat]
        d = dict(
            azimuth_deg=key,
            frames=len(fr),
            frames_under_1pct=sum(f["visible_fraction"] < 0.01 for f in fr),
            render_seconds_mean=round(float(np.mean([f["render_seconds"] for f in fr])), 1),
            map_px=[m["window_px"][2] - m["window_px"][0], m["window_px"][3] - m["window_px"][1]],
            map_covered=m["visible_fraction"],
            buildings_visible=m["buildings"],
            open_ground_seen=round(float((s & open_ground).sum() / open_ground.sum()), 4),
            road_seen=round(float((s & road).sum() / road.sum()), 4),
        )
        per_dir.append(d)
        log(f"{key}°: open ground seen {d['open_ground_seen']:.1%}, road seen {d['road_seen']:.1%}")

    res = dict(
        area=name,
        cell_m=cell,
        open_ground_ha=round(float(open_ground.sum() * cell**2 / 1e4), 2),
        road_ha=round(float(road.sum() * cell**2 / 1e4), 2),
        directions=per_dir,
        combinations=dict(
            open_ground=combo_shares(seen, open_ground), road=combo_shares(seen, road)
        ),
    )
    write_json(out / "stats.json", res)
    for c in res["combinations"]["road"]:
        if len(c["azimuths"]) > 1:
            og = next(
                x["share"]
                for x in res["combinations"]["open_ground"]
                if x["azimuths"] == c["azimuths"]
            )
            log(f"{'+'.join(map(str, c['azimuths']))}: open ground {og:.1%}, road {c['share']:.1%}")

    # road cells by number of directions that see them (grey = road seen by none)
    n = sum(s.astype(np.uint8) for s in seen.values())
    img = np.full(plan.shape + (3,), 255, np.uint8)
    img[in_land] = (235, 235, 230)
    ramp = np.array([(40, 40, 40), (215, 48, 39), (252, 141, 89), (145, 191, 219), (69, 117, 180)])
    img[road] = ramp[np.clip(n[road], 0, len(ramp) - 1)]
    Image.fromarray(img).save(out / "stats_road_visibility.png")
    log(f"-> {out / 'stats.json'}, {out / 'stats_road_visibility.png'}")


if __name__ == "__main__":
    main()
