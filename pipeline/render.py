"""Step 3 – orthographic renders of a tile scene (Blender/Cycles, headless).

For each projection in config.render.projections writes to out/<tile>/<projection>/:
  render_color.png   textured render (orthophoto drape + facade colours + lighting)
  render_depth.png   normalised view depth, 8-bit (near = white); render_depth16.png 16-bit
  render_edges.png   line drawing from normal / depth / class discontinuities
  render_mask.png    class colours (legend in mask_legend.json)
  render_mask_ids.png class ids 0..6 (8-bit, for machine use)
  render_building_ids.png building id as 24-bit RGB (id = R<<16|G<<8|B, 0 = none);
                     buildings.json maps id -> EGID / gml:id / pixel bbox
  render_annotated.png colour render with the core tile outline (buffer outside)
  camera.json        camera parameters (LV95) for reprojection / tiling later
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from build_scene import CLASSES  # noqa: E402
from common import load_config, tile_from_config, write_json  # noqa: E402


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def downslope_azimuth(dem: np.ndarray, res: float) -> float:
    """Azimuth (deg, clockwise from N) of the mean steepest descent."""
    gy, gx = np.gradient(dem.astype(float), res)  # gy: d/drow (southwards), gx: d/dE
    dzde, dzdn = gx.mean(), -gy.mean()
    return math.degrees(math.atan2(-dzde, -dzdn)) % 360


def building_axis(verts: np.ndarray, tris: np.ndarray, cls: np.ndarray) -> float:
    """Dominant wall orientation modulo 90 deg (area-weighted, 4-theta averaging)."""
    w = tris[cls == 1]
    a, b, c = verts[w[:, 0]], verts[w[:, 1]], verts[w[:, 2]]
    n = np.cross(b - a, c - a)
    horiz = np.hypot(n[:, 0], n[:, 1])
    th = np.arctan2(n[:, 0], n[:, 1])  # bearing of the wall normal
    s4, c4 = (horiz * np.sin(4 * th)).sum(), (horiz * np.cos(4 * th)).sum()
    return math.degrees(math.atan2(s4, c4) / 4) % 90


def choose_azimuth(downslope: float, axis: float) -> float:
    """Camera azimuth 45 deg off the building grid, closest to the downslope direction
    (camera on the low/lake side looking uphill)."""
    cands = [(axis + 45 + 90 * k) % 360 for k in range(4)]
    return min(cands, key=lambda a: abs((a - downslope + 180) % 360 - 180))


def setup_camera(bpy, scene, target, az, el, ortho_scale, res):
    from mathutils import Vector

    a, e = math.radians(az), math.radians(el)
    d = Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)))
    cam_data = bpy.data.cameras.get("isocam") or bpy.data.cameras.new("isocam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = ortho_scale
    cam_data.clip_start = 1.0
    cam_data.clip_end = 6000.0
    cam = bpy.data.objects.get("isocam") or bpy.data.objects.new("isocam", cam_data)
    if cam.name not in scene.collection.objects:
        scene.collection.objects.link(cam)
    cam.location = Vector(target) + d * 2500.0
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = (-d).to_track_quat("-Z", "Y")
    scene.camera = cam
    scene.render.resolution_x = scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    return cam


def setup_light(bpy, scene, sun_cfg, world_strength, cam_az):
    from mathutils import Vector

    az = (
        sun_cfg["azimuth_deg"]
        if "azimuth_deg" in sun_cfg
        else cam_az + sun_cfg["relative_azimuth_deg"]
    )
    a, e = math.radians(az), math.radians(sun_cfg["elevation_deg"])
    to_sun = Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)))
    ld = bpy.data.lights.new("sun", "SUN")
    ld.energy = sun_cfg["strength"]
    ld.angle = math.radians(1.0)
    ob = bpy.data.objects.new("sun", ld)
    scene.collection.objects.link(ob)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = (-to_sun).to_track_quat("-Z", "Y")
    world = bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.85, 0.9, 1.0, 1.0)
    bg.inputs["Strength"].default_value = world_strength


def override_materials(bpy, mode, class_png):
    """Swap every material for a flat emission: class colour, view depth or normal."""

    def emission(name, rgb=None, image=None, special=None):
        m = bpy.data.materials.get(name)
        if m:
            return m
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = 1.0
        if special == "depth":
            cd = nt.nodes.new("ShaderNodeCameraData")
            nt.links.new(cd.outputs["View Z Depth"], em.inputs["Color"])
        elif special in ("bid", "class_attr"):
            a = nt.nodes.new("ShaderNodeAttribute")
            a.attribute_name = "bid_color" if special == "bid" else "class_color"
            a.attribute_type = "GEOMETRY"
            nt.links.new(a.outputs["Color"], em.inputs["Color"])
        elif special == "normal":
            g = nt.nodes.new("ShaderNodeNewGeometry")
            vm = nt.nodes.new("ShaderNodeVectorMath")
            vm.operation = "MULTIPLY_ADD"
            vm.inputs[1].default_value = (0.5, 0.5, 0.5)
            vm.inputs[2].default_value = (0.5, 0.5, 0.5)
            nt.links.new(g.outputs["Normal"], vm.inputs[0])
            nt.links.new(vm.outputs["Vector"], em.inputs["Color"])
        elif image is not None:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = image
            tex.interpolation = "Closest"
            uvn = nt.nodes.new("ShaderNodeUVMap")
            uvn.uv_map = "plan"
            nt.links.new(uvn.outputs["UV"], tex.inputs["Vector"])
            nt.links.new(tex.outputs["Color"], em.inputs["Color"])
        else:
            em.inputs["Color"].default_value = (*rgb, 1.0)
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    by_name = {v[0]: k for k, v in CLASSES.items()}
    class_img = bpy.data.images.get("classes_mask")
    if class_img is None:
        class_img = bpy.data.images.load(str(class_png.resolve()))
        class_img.name = "classes_mask"
        class_img.colorspace_settings.name = "Non-Color"
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        if "_slot_classes" not in ob:  # remember classes from the original materials
            ob["_slot_classes"] = [s.material.get("mask_class") for s in ob.material_slots]
        for slot, cls in zip(ob.material_slots, ob["_slot_classes"]):
            if mode == "depth":
                m = emission("data_depth", special="depth")
            elif mode == "normal":
                m = emission("data_normal", special="normal")
            elif mode == "bid":
                m = (
                    emission("data_bid", special="bid")
                    if "bid_color" in ob.data.attributes
                    else emission("data_none", rgb=(0.0, 0.0, 0.0))
                )
            elif cls == "mesh":  # textured mesh: per-face classes from build_mesh_scene.py
                m = emission("mask_mesh", special="class_attr")
            elif cls == "terrain":
                m = emission("mask_terrain", image=class_img)
            else:
                m = emission(f"mask_{cls}", rgb=[c / 255.0 for c in CLASSES[by_name[cls]][1]])
            slot.material = m


def read_exr(path):
    import OpenEXR

    with OpenEXR.File(str(path), separate_channels=True) as f:
        ch = f.channels()
        return {k: np.asarray(v.pixels) for k, v in ch.items()}


def find(ch, *suffixes):
    for s in suffixes:
        for k in ch:
            if k.endswith(s):
                return ch[k]
    raise KeyError(f"{suffixes} not in {list(ch)}")


def edges_from(normal, depth, ids, alpha, px_m):
    """Normal-angle, depth-jump and class-change edges -> bool image."""
    valid = alpha > 0.5
    e = np.zeros(ids.shape, bool)
    for axis in (0, 1):
        n0 = normal
        n1 = np.roll(normal, -1, axis=axis)
        cosang = np.clip((n0 * n1).sum(-1), -1, 1)
        dz = np.abs(depth - np.roll(depth, -1, axis=axis))
        cid = ids != np.roll(ids, -1, axis=axis)
        v = valid & np.roll(valid, -1, axis=axis)
        # depth jump threshold: a few pixels' worth of slope + 0.6 m
        edge = v & ((cosang < math.cos(math.radians(28))) | (dz > 0.6 + 3 * px_m) | cid)
        edge |= valid ^ np.roll(valid, -1, axis=axis)
        e |= edge
    return e


def render_passes(bpy, scene, rc, class_png: Path, color_path: Path):
    """Colour render (Cycles, written to color_path) plus flat data passes.

    Returns (passes, colour seconds, has_hidden): passes maps class / depth / normal / bid
    (and ground, for LOD2 scenes with separate building/tree objects) to EXR channels.
    """
    # ---------------- colour
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = rc["samples"]
    scene.cycles.seed = 0
    scene.cycles.use_denoising = True
    scene.cycles.filter_width = 1.5
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.filepath = str(color_path)
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    t_color = time.time() - t0
    log(f"  colour {t_color:.1f}s")

    # ---------------- data passes: flat emission renders, 1 sample, no AA.
    # (bpy 5.x does not write Z/Normal passes to multilayer EXR in background
    # mode, so depth and normals are rendered as emission shaders instead.)
    saved = {
        ob.name: [s.material for s in ob.material_slots]
        for ob in bpy.data.objects
        if ob.type == "MESH"
    }
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.cycles.filter_width = 0.01
    scene.cycles.max_bounces = 0
    world_strength = scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    for ob in bpy.data.objects:
        if ob.type == "LIGHT":
            ob.hide_render = True
    ims = scene.render.image_settings
    ims.file_format = "OPEN_EXR"
    ims.color_mode = "RGBA"
    ims.color_depth = "32"
    tmpdir = Path(tempfile.mkdtemp())
    passes = {}
    t0 = time.time()
    for mode in ("class", "depth", "normal", "bid"):
        override_materials(bpy, mode, class_png)
        scene.render.filepath = str(tmpdir / f"{mode}.exr")
        bpy.ops.render.render(write_still=True)
        passes[mode] = read_exr(tmpdir / f"{mode}.exr")
    # ground-only class pass (buildings + trees hidden) to measure occlusion
    hidden = [ob for ob in bpy.data.objects if ob.name in ("buildings", "trees")]
    if hidden:
        for ob in hidden:
            ob.hide_render = True
        override_materials(bpy, "class", class_png)
        scene.render.filepath = str(tmpdir / "ground.exr")
        bpy.ops.render.render(write_still=True)
        passes["ground"] = read_exr(tmpdir / "ground.exr")
        for ob in hidden:
            ob.hide_render = False
    log(f"  data passes {time.time() - t0:.1f}s")
    # restore
    for ob in bpy.data.objects:
        if ob.name in saved:
            for s, m in zip(ob.material_slots, saved[ob.name]):
                s.material = m
        if ob.type == "LIGHT":
            ob.hide_render = False
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = world_strength
    scene.cycles.max_bounces = 12
    shutil.rmtree(tmpdir, ignore_errors=True)
    return passes, t_color, bool(hidden)


def write_pass_images(passes, out_dir: Path, px_m: float, blist: dict) -> dict:
    """Mask, class ids, depth, building ids (+ buildings.json) and edges from the passes.
    Returns the arrays the caller may still need (ids, depth, alpha, near, far, pal)."""
    ch = passes["class"]
    rgb = np.dstack([find(ch, "R"), find(ch, "G"), find(ch, "B")])
    alpha = find(ch, "A")
    depth = find(passes["depth"], "R")
    nc = passes["normal"]
    normal = np.dstack([find(nc, "R"), find(nc, "G"), find(nc, "B")]) * 2.0 - 1.0
    # EXR rows are top-down already (OpenEXR convention)
    pal = np.array([c for _, c in [CLASSES[i] for i in range(len(CLASSES))]], np.float32) / 255.0
    dist = ((rgb[..., None, :] - pal[None, None]) ** 2).sum(-1)
    ids = dist.argmin(-1).astype(np.uint8)
    ids[alpha < 0.5] = 0
    lut = (pal * 255).astype(np.uint8)
    Image.fromarray(lut[ids]).save(out_dir / "render_mask.png")
    Image.fromarray(ids).save(out_dir / "render_mask_ids.png")

    valid = alpha > 0.5
    dv = depth[valid]
    near, far = (float(dv.min()), float(dv.max())) if dv.size else (0.0, 1.0)
    dn = np.zeros_like(depth)
    dn[valid] = 1.0 - (depth[valid] - near) / max(far - near, 1e-6)
    Image.fromarray((dn * 65535).astype(np.uint16)).save(out_dir / "render_depth16.png")
    Image.fromarray((dn * 255).round().astype(np.uint8)).save(out_dir / "render_depth.png")

    # building IDs: 24-bit RGB code, 0 = none
    bc = passes["bid"]
    code = np.dstack([find(bc, "R"), find(bc, "G"), find(bc, "B")])
    code = np.rint(np.clip(code, 0, 1) * 255).astype(np.int64)
    code[alpha < 0.5] = 0
    bids = (code[..., 0] << 16) | (code[..., 1] << 8) | code[..., 2]
    Image.fromarray(code.astype(np.uint8)).save(out_dir / "render_building_ids.png")
    vis = []
    for k in np.unique(bids[bids > 0]):
        rr, cc = np.nonzero(bids == k)
        b = blist.get(int(k), {})
        vis.append(
            dict(
                id=int(k),
                egid=b.get("egid"),
                gml_id=b.get("gml_id"),
                kind=b.get("kind"),
                height_m=b.get("height_m"),
                pixels=int(len(rr)),
                bbox_px=[int(cc.min()), int(rr.min()), int(cc.max()) + 1, int(rr.max()) + 1],
            )
        )
    write_json(out_dir / "buildings.json", sorted(vis, key=lambda v: (-v["pixels"], v["id"])))
    log(f"  {len(vis)} buildings visible in frame")

    e = edges_from(normal, depth, ids, alpha, px_m)
    Image.fromarray(np.where(e, 0, 255).astype(np.uint8)).save(out_dir / "render_edges.png")
    return dict(ids=ids, depth=depth, alpha=alpha, near=near, far=far, pal=pal)


def render_projection(bpy, cfg, tile, work, out_dir, name, elevation, azimuth, target, info):
    scene = bpy.context.scene
    rc = cfg["render"]
    res = rc["resolution"]
    if rc.get("metres_per_pixel"):  # fixed map scale (same for every tile)
        ortho_scale = rc["metres_per_pixel"] * rc["resolution"]
    else:  # frame the core tile
        ortho_scale = tile.size * math.sqrt(2) * rc["frame_margin"]
    cam = setup_camera(bpy, scene, target, azimuth, elevation, ortho_scale, res)
    out_dir.mkdir(parents=True, exist_ok=True)
    px_m = ortho_scale / res

    passes, t_color, has_hidden = render_passes(
        bpy, scene, rc, work / "classes.png", out_dir / "render_color.png"
    )
    blist = {b["id"]: b for b in json.loads((work / "buildings.json").read_text())}
    r = write_pass_images(passes, out_dir, px_m, blist)
    ids, near, far, pal = r["ids"], r["near"], r["far"], r["pal"]

    # ---------------- annotate core outline (projected along terrain)
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector

    d = np.load(work / "scene_data.npz")
    dem, dres = d["dem"], info["dem_res"]
    ext, core = tile.ext, tile.core

    def z_at(x, y):
        c = int(np.clip((x - ext[0]) / dres, 0, dem.shape[1] - 1))
        r = int(np.clip((ext[3] - y) / dres, 0, dem.shape[0] - 1))
        return float(dem[r, c])

    pts = []
    x0, y0, x1, y1 = core
    for (ax, ay), (bx, by) in zip(
        [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], [(x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    ):
        for t in np.linspace(0, 1, 60):
            x, y = ax + (bx - ax) * t, ay + (by - ay) * t
            p = world_to_camera_view(scene, cam, Vector((x - tile.cx, y - tile.cy, z_at(x, y))))
            pts.append((p.x * res, (1 - p.y) * res))
    # occlusion stats inside the projected core outline
    core_mask = Image.new("L", (res, res), 0)
    ImageDraw.Draw(core_mask).polygon(pts, fill=1)
    core_mask = np.array(core_mask, bool)
    occl = {"note": "not available for mesh scenes"}
    if has_hidden:  # single-surface mesh: buildings can't be hidden, no occlusion stat
        occl = {}
        gch = passes["ground"]
        g_rgb = np.dstack([find(gch, "R"), find(gch, "G"), find(gch, "B")])
        g_ids = ((g_rgb[..., None, :] - pal[None, None]) ** 2).sum(-1).argmin(-1)
        g_ids[find(gch, "A") < 0.5] = 0
        for k in (1, 2, 3, 4):
            tot = int(((g_ids == k) & core_mask).sum())
            vis = int(((ids == k) & (g_ids == k) & core_mask).sum())
            occl[CLASSES[k][0]] = None if tot == 0 else round(1 - vis / tot, 3)
        gnd = np.isin(g_ids, (1, 2, 3, 4)) & core_mask
        occl["all_ground"] = round(
            1.0 - float((np.isin(ids, (1, 2, 3, 4)) & gnd).sum()) / max(int(gnd.sum()), 1), 3
        )
    log(f"  hidden ground share in core (by buildings/trees): {occl}")

    im = Image.open(out_dir / "render_color.png").convert("RGBA")
    bg = Image.new("RGBA", im.size, (40, 40, 48, 255))
    bg.alpha_composite(im)
    dr = ImageDraw.Draw(bg)
    dr.line(pts + [pts[0]], fill=(255, 230, 0, 255), width=2)
    bg.convert("RGB").save(out_dir / "render_annotated.png")

    m = cam.matrix_world
    write_json(
        out_dir / "camera.json",
        dict(
            projection=name,
            elevation_deg=elevation,
            azimuth_deg=azimuth,
            ortho_scale_m=ortho_scale,
            resolution=res,
            metres_per_pixel=px_m,
            target_lv95=[target[0] + tile.cx, target[1] + tile.cy, target[2]],
            location_lv95=[m[0][3] + tile.cx, m[1][3] + tile.cy, m[2][3]],
            matrix_world_local=[list(r) for r in m],
            local_origin_lv95=[tile.cx, tile.cy, 0.0],
            depth_range_m=[near, far],
            render_seconds_colour=t_color,
            core_outline_px=[list(map(float, p)) for p in pts[::15]],
            occluded_ground_share_core=occl,
        ),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--center", nargs=2, type=float, metavar=("E", "N"))
    ap.add_argument("--size", type=float, help="override tile size in m (core, without buffer)")
    ap.add_argument("--name")
    ap.add_argument("--only", nargs="*", help="subset of projections")
    ap.add_argument(
        "--azimuth", type=float, help="camera azimuth in deg (overrides render.azimuth_deg)"
    )
    ap.add_argument(
        "--mpp", type=float, help="metres per pixel (overrides render.metres_per_pixel)"
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.center:
        cfg["tile"]["center_lv95"] = args.center
    if args.size:
        cfg["tile"]["size_m"] = args.size
    if args.name:
        cfg["tile"]["name"] = args.name
    if args.mpp:
        cfg["render"]["metres_per_pixel"] = args.mpp
    if args.azimuth is not None:
        cfg["render"]["azimuth_deg"] = args.azimuth
    tile = tile_from_config(cfg)
    tname = cfg["tile"]["name"]
    work = cfg["paths"]["work"] / tname
    info = json.loads((work / "scene_info.json").read_text())

    import bpy

    bpy.ops.wm.open_mainfile(filepath=str((work / "scene.blend").resolve()))
    scene = bpy.context.scene
    rc = cfg["render"]

    d = np.load(work / "scene_data.npz")
    dem, dres = d["dem"], info["dem_res"]
    b = int(tile.buffer / dres)
    core_dem = dem[b:-b, b:-b]
    downslope = downslope_azimuth(core_dem, dres)
    axis = building_axis(d["verts"], d["tris"], d["bcls"])
    if rc["azimuth_deg"] == "auto":
        az = round(choose_azimuth(downslope, axis), 1)
    elif rc["azimuth_deg"] == "auto_north":  # diagonal to north instead of the building grid
        az = choose_azimuth(downslope, 0.0)
    else:
        az = float(rc["azimuth_deg"])
    log(
        f"terrain falls towards {downslope:.0f}°, building grid at {axis:.1f}° (mod 90) "
        f"-> camera azimuth {az}° (looking {(az + 180) % 360:.0f}°)"
    )
    setup_light(bpy, scene, rc["sun"], rc.get("world_strength", 0.5), az)
    target = (0.0, 0.0, float(np.median(core_dem)))

    for pname, p in rc["projections"].items():
        if args.only and pname not in args.only:
            continue
        log(f"projection {pname}: elevation {p['elevation_deg']}°")
        render_projection(
            bpy,
            cfg,
            tile,
            work,
            cfg["paths"]["out"] / tname / pname,
            pname,
            p["elevation_deg"],
            az,
            target,
            info,
        )
    write_json(
        cfg["paths"]["out"] / tname / "mask_legend.json",
        {str(k): {"name": v[0], "rgb": v[1]} for k, v in CLASSES.items()},
    )
    write_json(
        cfg["paths"]["out"] / tname / "scene_info.json",
        {
            **info,
            "downslope_azimuth_deg": downslope,
            "building_axis_deg": axis,
            "camera_azimuth_deg": az,
        },
    )


if __name__ == "__main__":
    main()
