"""Phase 1 – frame lattice of a map area: list and render the frames of one direction.

    python pipeline/frames.py --area wollishofen --azimuth 36 --list
    python pipeline/frames.py --area wollishofen --azimuth 36 [--only ID ...] [--limit N]

* Lattice geometry: pipeline/lattice.py (one global pixel lattice per direction, origin
  `render.lattice.origin_lv95`, frames of `frame_px` at `stride_px`).
* Frames: every lattice window that sees the render area (area polygon between the
  lowest ground and the highest ground + building margin). Each frame lists the chunks
  whose extent it can see; only those are loaded.
* Cameras sit `camera_distance_m` in front of the lattice plane (through the lattice
  origin, normal to the view) and clip at twice that; every frame checks that all its
  chunks lie inside the clip range (a too short distance silently cut off the far side).
* Per frame (out/<area>/<projection>_az<AAA>/frames/<id>/): render_color.png, mask,
  mask ids, depth (per-frame normalised, as for single tiles), render_depth_cm.png
  (16-bit, 0 = nothing; depth behind the lattice plane = depth_base_m + value * 5 cm,
  depth_base_m in frame.json, so values are comparable across frames),
  edges, building ids (global IDs) + buildings.json, and frame.json with the camera
  and a SHA-256 checksum of every image. Rendering is deterministic (fixed seed).
* Existing frames are skipped unless --force; lattice.json lists all frames.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from chunks import built_chunks  # noqa: E402
from common import load_area, load_config, write_json  # noqa: E402
from lattice import (  # noqa: E402
    View,
    box_corners,
    box_px_bounds,
    cell_corners,
    cells_px_bounds,
    clip_range_ok,
    frame_id,
    frame_window,
    frames_for_region,
    overlaps,
    screen_region,
)

DEPTH_STEP_M = 0.05  # render_depth_cm.png: depth_base_m + value * 5 cm behind the plane


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan_lattice(cfg: dict, area_name: str, azimuth: float) -> dict:
    """Frames of one direction with the chunks each frame needs."""
    rc, lc = cfg["render"], cfg["render"]["lattice"]
    el = rc["projections"]["dimetric"]["elevation_deg"]
    view = View(azimuth, el, rc["metres_per_pixel"], lc["origin_lv95"])
    root = cfg["paths"]["work"] / "areas" / area_name
    chunks = json.loads((root / "chunks.json").read_text())
    chunks["chunks"] = built_chunks(root, chunks["chunks"])
    margin = lc["building_margin_m"]
    zlo, zhi = [], []
    for c in chunks["chunks"]:
        info_path = root / "chunks" / c["name"] / "scene_info.json"
        if not info_path.exists():
            raise SystemExit(f"chunk {c['name']} not built – run chunks.py --area {area_name}")
        info = json.loads(info_path.read_text())
        c["zmin"], c["zmax"] = info["dem_min"], info["dem_max"] + margin
        fp_path = root / "chunks" / c["name"] / "footprint.npz"
        if fp_path.exists():  # occupied mesh cells with their own height range
            f = np.load(fp_path)
            corners = cell_corners(f["ix"], f["iy"], float(f["cell_m"]), f["zmin"], f["zmax"])
            c["px_bounds"] = cells_px_bounds(view, corners)
        else:  # older chunk builds: the chunk box up to the DEM maximum + margin
            corners = box_corners(c["ext"], c["zmin"], c["zmax"])[None]
            c["px_bounds"] = np.array([box_px_bounds(view, c["ext"], c["zmin"], c["zmax"])])
        off = view.plane_offset(corners.reshape(-1, 3))
        c["offset"] = (float(off.min()), float(off.max()))
        zlo.append(info["dem_min"])
        zhi.append(info["dem_max"])
    area = load_area(cfg, area_name)
    region = screen_region(view, area, min(zlo), max(zhi) + margin)
    fp, st = lc["frame_px"], lc["stride_px"]
    frames = []
    for r, c in frames_for_region(region, fp, st):
        win = frame_window(r, c, fp, st)
        need = [ch for ch in chunks["chunks"] if overlaps(ch["px_bounds"], win).any()]
        if not need:  # the area polygon reaches in, but no chunk geometry does
            continue
        frames.append(
            dict(
                id=frame_id(r, c),
                r=r,
                c=c,
                window_px=win,
                chunks=[ch["name"] for ch in need],
                plane_offset_m=[
                    round(min(ch["offset"][0] for ch in need), 1),
                    round(max(ch["offset"][1] for ch in need), 1),
                ],
            )
        )
    return dict(
        area=area_name,
        azimuth_deg=azimuth,
        elevation_deg=el,
        metres_per_pixel=view.mpp,
        lattice_origin_lv95=list(lc["origin_lv95"]),
        frame_px=fp,
        stride_px=st,
        area_origin_lv95=chunks["origin_lv95"],
        region_px=[round(v, 1) for v in region.bounds],
        frames=frames,
        _view=view,
    )


class ChunkScene:
    """Blender scene that holds exactly the chunks the current frame needs."""

    def __init__(self, bpy, root: Path):
        self.bpy, self.root, self.loaded = bpy, root, set()

    def ensure(self, names: list[str]) -> None:
        bpy = self.bpy
        scene = bpy.context.scene
        for n in sorted(self.loaded - set(names)):
            ob = bpy.data.objects.get(f"mesh_{n}")
            if ob:
                bpy.data.objects.remove(ob)
            self.loaded.discard(n)
        bpy.data.orphans_purge(do_recursive=True)
        for n in sorted(set(names) - self.loaded):
            path = self.root / "chunks" / n / "scene.blend"
            with bpy.data.libraries.load(str(path.resolve()), link=False) as (src, dst):
                dst.objects = [o for o in src.objects if o == f"mesh_{n}"]
            for ob in dst.objects:
                scene.collection.objects.link(ob)
            self.loaded.add(n)


def render_frame(bpy, cfg, plan, frame, out_dir: Path, registry: dict, class_png: Path):
    from mathutils import Vector

    from render import render_passes, write_pass_images

    view, lc, rc = plan["_view"], cfg["render"]["lattice"], cfg["render"]
    scene = bpy.context.scene
    fp, st = plan["frame_px"], plan["stride_px"]
    centre = (frame["c"] * st + fp / 2, frame["r"] * st + fp / 2)
    p = view.camera_point(centre)  # LV95, on the shared camera plane
    ox, oy = plan["area_origin_lv95"]
    loc = Vector((p[0] - ox, p[1] - oy, p[2])) + Vector(view.d) * lc["camera_distance_m"]
    cam_data = bpy.data.cameras.get("framecam") or bpy.data.cameras.new("framecam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = fp * view.mpp
    dist = lc["camera_distance_m"]
    cam_data.clip_start, cam_data.clip_end = 1.0, 2.0 * dist
    if not clip_range_ok(frame["plane_offset_m"], dist, 1.0, 2.0 * dist):
        raise SystemExit(
            f"frame {frame['id']}: chunks at plane offsets {frame['plane_offset_m']} m fall "
            f"outside the clip range – raise render.lattice.camera_distance_m ({dist})"
        )
    cam = bpy.data.objects.get("framecam") or bpy.data.objects.new("framecam", cam_data)
    if cam.name not in scene.collection.objects:
        scene.collection.objects.link(cam)
    cam.location = loc
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = (-Vector(view.d)).to_track_quat("-Z", "Y")
    scene.camera = cam
    scene.render.resolution_x = scene.render.resolution_y = fp
    scene.render.resolution_percentage = 100

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    passes, t_color, _ = render_passes(bpy, scene, rc, class_png, out_dir / "render_color.png")
    # re-save without Blender's metadata (render date/time), so equal pixels = equal bytes
    color = out_dir / "render_color.png"
    Image.open(color).copy().save(color)
    r = write_pass_images(passes, out_dir, view.mpp, registry)
    # depth behind the lattice plane: whole-metre base per frame + 5 cm steps (0 = nothing)
    valid = r["alpha"] > 0.5
    behind = r["depth"] - dist
    base = float(np.floor(behind[valid].min()) - 1) if valid.any() else 0.0
    dcm = np.where(valid, np.rint((behind - base) / DEPTH_STEP_M), 0)
    if dcm.max() > 65535:
        raise SystemExit(f"frame {frame['id']}: depth range exceeds 16 bit at 5 cm steps")
    Image.fromarray(dcm.astype(np.uint16)).save(out_dir / "render_depth_cm.png")
    files = sorted(out_dir.glob("render_*.png")) + [out_dir / "buildings.json"]
    write_json(
        out_dir / "frame.json",
        dict(
            **{k: frame[k] for k in ("id", "r", "c", "window_px", "chunks", "plane_offset_m")},
            area=plan["area"],
            azimuth_deg=plan["azimuth_deg"],
            elevation_deg=plan["elevation_deg"],
            metres_per_pixel=view.mpp,
            camera_target_lv95=[float(v) for v in p],
            camera_location_lv95=[float(loc[0] + ox), float(loc[1] + oy), float(loc[2])],
            camera_distance_m=dist,
            depth_base_m=base,
            depth_step_m=DEPTH_STEP_M,
            visible_fraction=round(float((r["alpha"] > 0.5).mean()), 4),
            render_seconds=round(time.time() - t0, 1),
            render_seconds_colour=round(t_color, 1),
            sha256={f.name: sha256(f) for f in files},
        ),
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config")
    ap.add_argument("--area", help="area key in config.yaml (default: areas.default)")
    ap.add_argument("--azimuth", type=float, help="direction (default: first of directions_deg)")
    ap.add_argument("--list", action="store_true", help="write lattice.json only")
    ap.add_argument("--only", nargs="*", help="frame ids to render")
    ap.add_argument("--limit", type=int, help="render at most N frames")
    ap.add_argument("--force", action="store_true", help="re-render existing frames")
    ap.add_argument("--out-suffix", default="", help="render into frames<suffix>/ (tests)")
    args = ap.parse_args()

    from build_scene import log

    cfg = load_config(args.config)
    name = args.area or cfg["areas"]["default"]
    az = args.azimuth if args.azimuth is not None else cfg["render"]["directions_deg"][0]
    if cfg["render"]["lattice"]["frame_px"] != cfg["render"]["resolution"]:
        raise SystemExit("render.lattice.frame_px must equal render.resolution")
    plan = plan_lattice(cfg, name, az)
    out = cfg["paths"]["out"] / name / f"dimetric_az{az:03.0f}"
    write_json(out / "lattice.json", {k: v for k, v in plan.items() if not k.startswith("_")})
    n_ch = [len(f["chunks"]) for f in plan["frames"]]
    log(
        f"area '{name}', azimuth {az}°: {len(plan['frames'])} frames, "
        f"{min(n_ch)}–{max(n_ch)} chunks each -> {out / 'lattice.json'}"
    )
    if args.list:
        return

    todo = [f for f in plan["frames"] if not args.only or f["id"] in args.only]
    fdir = out / f"frames{args.out_suffix}"
    if not args.force:
        todo = [f for f in todo if not (fdir / f["id"] / "frame.json").exists()]
    if args.limit:
        todo = todo[: args.limit]
    if not todo:
        log("nothing to render")
        return

    import bpy

    from render import setup_light

    root = cfg["paths"]["work"] / "areas" / name
    registry = {b["id"]: b for b in json.loads((root / "buildings.json").read_text())}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    setup_light(bpy, scene, cfg["render"]["sun"], cfg["render"].get("world_strength", 0.5), az)
    chunks = ChunkScene(bpy, root)
    for k, f in enumerate(todo, 1):
        t0 = time.time()
        log(f"=== frame {k}/{len(todo)} {f['id']}: chunks {', '.join(f['chunks'])}")
        chunks.ensure(f["chunks"])
        log(f"  chunks loaded in {time.time() - t0:.0f} s")
        class_png = root / "chunks" / f["chunks"][0] / "classes.png"
        render_frame(bpy, cfg, plan, f, fdir / f["id"], registry, class_png)
        log(f"  frame done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
