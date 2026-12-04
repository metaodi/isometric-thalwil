"""Step 2 – build the 3D scene for one tile and save it as a .blend file.

Stage A (numpy, cached in data/work/<tile>/):
  * DEM tiles  -> terrain height grid           (swissALTI3D, 0.5 m)
  * DOP tiles  -> RGB texture over the extent    (SWISSIMAGE 10 cm)
  * CityGML    -> triangle meshes, roof/wall     (swissBUILDINGS3D 3.0)
  * LiDAR      -> canopy height model -> tree tops (swissSURFACE3D, class 3)
  * streets    -> road raster (buffered centre lines)
  * class raster (ground/road/water/vegetation) for the mask render
Stage B (bpy): assemble terrain, buildings, trees and lake plane with
materials, save data/work/<tile>/scene.blend.

Blender works in a local frame: x = E - cx, y = N - cy, z = H (m a.s.l.).
That is a pure translation of LV95, so nothing is reprojected.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.merge import merge
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, load_config, tile_from_config, write_json  # noqa: E402

CLASSES = {  # id: (name, mask colour RGB 0-255)
    0: ("background", (0, 0, 0)),
    1: ("ground", (196, 178, 128)),
    2: ("road", (120, 120, 120)),
    3: ("water", (40, 110, 230)),
    4: ("vegetation", (50, 170, 60)),
    5: ("building", (230, 60, 60)),  # facades / walls
    6: ("roof", (250, 170, 30)),
}


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# --------------------------------------------------------------------------- rasters
def mosaic(files, ext, res, resampling=Resampling.bilinear):
    srcs = [rasterio.open(f) for f in files]
    arr, tr = merge(srcs, bounds=ext, res=res, resampling=resampling)
    for s in srcs:
        s.close()
    return arr, tr


def load_dem(raw, ext, res):
    arr, tr = mosaic(sorted(glob.glob(str(raw / "dem" / "*.tif"))), ext, res)
    dem = arr[0].astype(np.float32)
    if (dem < -1000).any():
        log("  warning: DEM nodata inside extent, filling with nearest")
        bad = dem < -1000
        idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        dem = dem[tuple(idx)]
    return dem, tr


def load_ortho(raw, ext, res):
    arr, _ = mosaic(sorted(glob.glob(str(raw / "ortho" / "*.tif"))), ext, res)
    return np.moveaxis(arr[:3], 0, -1).astype(np.uint8)


# --------------------------------------------------------------------------- buildings
def parse_citygml(zip_paths, ext, cache: Path):
    """Return verts (N,3) in LV95, tris (M,3), cls (M,) 0=roof 1=wall, bid (M,)."""
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        if d["meta"].shape[1] >= 4:  # older caches lack the EGID column
            return d["verts"], d["tris"], d["cls"], d["bid"], [tuple(m) for m in d["meta"]]
    import mapbox_earcut as earcut
    from lxml import etree

    ns = {
        "bldg": "http://www.opengis.net/citygml/building/2.0",
        "gml": "http://www.opengis.net/gml",
        "gen": "http://www.opengis.net/citygml/generics/2.0",
    }
    B = f"{{{ns['bldg']}}}"
    x0, y0, x1, y1 = ext
    verts, tris, cls, bid, meta = [], [], [], [], []
    nv = 0

    def ring(el):
        return np.array(el.text.split(), dtype=np.float64).reshape(-1, 3)

    def triangulate(ext_ring, holes):
        if len(ext_ring) and np.allclose(ext_ring[0], ext_ring[-1]):
            ext_ring = ext_ring[:-1]
        holes = [h[:-1] if np.allclose(h[0], h[-1]) else h for h in holes]
        if not holes and len(ext_ring) == 3:
            return ext_ring, np.array([[0, 1, 2]])
        pts = np.vstack([ext_ring] + holes)
        # project on the plane's dominant axis
        n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        for i in range(2, len(pts) - 1):
            if np.linalg.norm(n) > 1e-9:
                break
            n = np.cross(pts[1] - pts[0], pts[i + 1] - pts[0])
        drop = int(np.argmax(np.abs(n)))
        p2 = np.delete(pts, drop, axis=1)
        ends = np.cumsum([len(ext_ring)] + [len(h) for h in holes]).astype(np.uint32)
        t = earcut.triangulate_float64(p2, ends).reshape(-1, 3)
        return pts, t

    for zp in zip_paths:
        with zipfile.ZipFile(zp) as z:
            gml = [n for n in z.namelist() if n.endswith(".gml")][0]
            log(f"  parsing {Path(zp).name}:{gml}")
            with z.open(gml) as fh:
                for _, b in etree.iterparse(fh, tag=B + "Building", huge_tree=True):
                    poslists = b.findall(".//gml:posList", ns)
                    if not poslists:  # building without geometry (seen in Oerlikon)
                        b.clear()
                        continue
                    # quick bbox test on first coordinates of each list
                    xy = np.array([p.text.split()[:2] for p in poslists], dtype=float)
                    # keep buildings whose centroid lies inside the extent
                    mx, my = xy.mean(axis=0)
                    if not (x0 <= mx <= x1 and y0 <= my <= y1):
                        b.clear()
                        continue
                    kind = b.find(".//gen:stringAttribute[@name='OBJEKTART']/gen:value", ns)
                    kind = kind.text if kind is not None else ""
                    if kind == "Unterirdisches Gebaeude":
                        b.clear()
                        continue
                    this = len(meta)
                    mh = b.find(".//bldg:measuredHeight", ns)
                    egid = b.find(".//gen:*[@name='EGID']/gen:value", ns)
                    meta.append(
                        (
                            b.get(f"{{{ns['gml']}}}id"),
                            kind,
                            float(mh.text) if mh is not None else np.nan,
                            egid.text.strip() if egid is not None and egid.text else "",
                        )
                    )
                    for surf_tag, c in (("RoofSurface", 0), ("WallSurface", 1)):
                        for s in b.iter(B + surf_tag):
                            for poly in s.iter(f"{{{ns['gml']}}}Polygon"):
                                ext_el = poly.find("gml:exterior//gml:posList", ns)
                                holes = [
                                    ring(h) for h in poly.findall("gml:interior//gml:posList", ns)
                                ]
                                try:
                                    p, t = triangulate(ring(ext_el), holes)
                                except Exception:
                                    continue
                                if len(t) == 0:
                                    continue
                                verts.append(p)
                                tris.append(t + nv)
                                nv += len(p)
                                cls.append(np.full(len(t), c, np.uint8))
                                bid.append(np.full(len(t), this, np.int32))
                    b.clear()
    verts = np.vstack(verts)
    tris = np.vstack(tris).astype(np.int64)
    cls = np.concatenate(cls)
    bid = np.concatenate(bid)
    meta = np.array(meta, dtype=object)
    np.savez_compressed(cache, verts=verts, tris=tris, cls=cls, bid=bid, meta=meta)
    return verts, tris, cls, bid, list(meta)


# --------------------------------------------------------------------------- lidar
def load_lidar_veg(raw, ext):
    import laspy

    xs, ys, zs, cs = [], [], [], []
    for f in sorted(glob.glob(str(raw / "lidar" / "*.copc.laz"))):
        with laspy.CopcReader.open(f) as r:
            b = laspy.copc.Bounds(mins=np.array(ext[:2]), maxs=np.array(ext[2:]))
            p = r.query(b)
        c = np.asarray(p.classification)
        xs.append(np.asarray(p.x))
        ys.append(np.asarray(p.y))
        zs.append(np.asarray(p.z))
        cs.append(c)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(zs), np.concatenate(cs)


def grid_index(x, y, ext, res, shape):
    col = ((x - ext[0]) / res).astype(int)
    row = ((ext[3] - y) / res).astype(int)
    ok = (row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
    return row, col, ok


def find_trees(x, y, z, dem, dem_res, ext, tcfg, ortho, ortho_res):
    res = tcfg["chm_resolution_m"]
    w = int(round((ext[2] - ext[0]) / res))
    h = int(round((ext[3] - ext[1]) / res))
    top = np.full((h, w), -np.inf, np.float32)
    r, c, ok = grid_index(x, y, ext, res, (h, w))
    np.maximum.at(top, (r[ok], c[ok]), z[ok].astype(np.float32))
    # DEM sampled at CHM cell centres
    f = int(round(res / dem_res))
    ground = dem[: h * f, : w * f].reshape(h, f, w, f).mean(axis=(1, 3))
    chm = np.where(np.isfinite(top), top - ground, 0).astype(np.float32)
    chm = ndimage.median_filter(chm, 3)
    win = max(3, int(round(tcfg["peak_window_m"] / res)) | 1)
    peaks = (chm == ndimage.maximum_filter(chm, win)) & (chm >= tcfg["min_height_m"])
    rr, cc = np.nonzero(peaks)
    hts = chm[rr, cc]
    order = np.argsort(-hts)[: tcfg["max_trees"]]
    rr, cc, hts = rr[order], cc[order], hts[order]
    tx = ext[0] + (cc + 0.5) * res
    ty = ext[3] - (rr + 0.5) * res
    tz = ground[rr, cc]
    # crown radius from the canopy blob extent (distance to where CHM < 50% height)
    radius = np.clip(0.22 * hts + 1.0, 1.5, 6.0)
    # crown colour: mean ortho colour around the top, slightly darkened
    cols = []
    for x_, y_, r_ in zip(tx, ty, radius):
        oc = int((x_ - ext[0]) / ortho_res)
        orow = int((ext[3] - y_) / ortho_res)
        k = max(1, int(r_ * 0.6 / ortho_res))
        patch = ortho[max(0, orow - k) : orow + k, max(0, oc - k) : oc + k].reshape(-1, 3)
        cols.append(np.median(patch, axis=0) / 255.0 if len(patch) else (0.2, 0.35, 0.15))
    return dict(x=tx, y=ty, z=tz, h=hts, r=radius, col=np.array(cols)), chm


# --------------------------------------------------------------------------- roads
def road_raster(work_root, raw, ext, res, shape, buffer_m):
    import shapely
    from pyogrio.raw import read as ogr_read
    from rasterio import features
    from shapely.geometry import box

    gdb = work_root / "streets" / "amtliches-strassenverzeichnis_ch_2056.gdb"
    if not gdb.exists():  # zip uses backslash paths – extract manually
        zp = next((raw / "streets").glob("*.gdb.zip"))
        with zipfile.ZipFile(zp) as z:
            for n in z.namelist():
                out = work_root / "streets" / n.replace("\\", "/")
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(z.read(n))
    tr = rasterio.transform.from_origin(ext[0], ext[3], res, res)
    shapes = []

    def geoms(layer):
        _, _, wkb, _ = ogr_read(gdb, layer=layer, bbox=ext, read_geometry=True, columns=[])
        return [g for g in shapely.from_wkb(wkb) if g is not None]

    shapes += [(g.buffer(buffer_m, cap_style="flat"), 1) for g in geoms("PURE_LIN")]
    shapes += [(g, 1) for g in geoms("PURE_PLY")]
    shapes = [(g.intersection(box(*ext)), v) for g, v in shapes]
    shapes = [(g, v) for g, v in shapes if not g.is_empty]
    if not shapes:
        return np.zeros(shape, bool)
    return features.rasterize(shapes, out_shape=shape, transform=tr, fill=0).astype(bool)


def lake_raster(raw, ext, res, shape, buffer_m):
    """Lake polygons (VECTOR25, cached by area.py in raw/area/lakes_*.json) grown by
    buffer_m, rasterised; None if no lake file was fetched (old tiles, e.g. Thalwil)."""
    from rasterio import features
    from shapely.geometry import box
    from shapely.geometry import shape as to_shape

    files = sorted((raw / "area").glob("lakes_*.json"))
    if not files:
        return None
    polys = [
        to_shape(r["geometry"])
        for f in files
        for r in json.loads(f.read_text(encoding="utf-8"))["results"]
    ]
    shapes = [(p.buffer(buffer_m).intersection(box(*ext)), 1) for p in polys]
    shapes = [(g, v) for g, v in shapes if not g.is_empty]
    if not shapes:
        return np.zeros(shape, bool)
    tr = rasterio.transform.from_origin(ext[0], ext[3], res, res)
    return features.rasterize(shapes, out_shape=shape, transform=tr, fill=0).astype(bool)


def river_fill(dem, res, seeds, seed_level, wc: dict):
    """Grow sparse LiDAR water (seeds, level in m per seed pixel) over connected flat
    terrain near the level of the nearest seed (config `scene.water`)."""
    if not seeds.any():
        return np.zeros_like(seeds)
    dist, (ir, ic) = ndimage.distance_transform_edt(~seeds, return_indices=True)
    level = seed_level[ir, ic]
    gy, gx = np.gradient(ndimage.uniform_filter(dem, 5), res)
    cand = (
        (dem <= level + wc["fill_above_m"])
        & (dem >= level - wc["fill_below_m"])
        & (dist * res <= wc["fill_max_m"])
        & (np.hypot(gx, gy) < wc["fill_max_slope"])
    )
    lab, _ = ndimage.label(cand)
    keep = np.unique(lab[seeds & cand])
    return np.isin(lab, keep[keep > 0])


def water_mask(dem, res, lake_level, near_lake, water_lidar, lidar_level, wc: dict):
    """Water class: terrain at lake level, but only next to a mapped lake (the Limmat
    valley lies below the Zürichsee level), plus the LiDAR water points, grown along
    rivers (river_fill); near_lake None = no lake polygons, old rule."""
    at_lake = dem <= lake_level + 0.2
    seeds = water_lidar
    if near_lake is not None:
        at_lake &= near_lake
        clear = int(round(wc["seed_lake_clearance_m"] / res))
        if clear and near_lake.any():
            seeds = seeds & (ndimage.distance_transform_edt(~near_lake) > clear)
    lidar = ndimage.binary_closing(water_lidar, iterations=2)
    return at_lake | lidar | river_fill(dem, res, seeds, lidar_level, wc)


# --------------------------------------------------------------------------- stage A
def prepare(cfg, tile, work: Path):
    raw = cfg["paths"]["raw"]
    sc = cfg["scene"]
    ext = tile.ext
    dres, ores = sc["terrain_resolution_m"], sc["ortho_resolution_m"]
    lake = sc["lake_level_m"]

    log("DEM ...")
    dem, _ = load_dem(raw, ext, dres)
    log(f"  {dem.shape}, {dem.min():.1f}..{dem.max():.1f} m")

    log("ortho ...")
    ortho_png = work / "ortho.png"
    ortho = load_ortho(raw, ext, ores)
    Image.fromarray(ortho).save(ortho_png)
    log(f"  {ortho.shape}")

    log("buildings ...")
    zips = sorted(glob.glob(str(raw / "buildings" / "*.citygml.zip")))
    verts, tris, bcls, bid, meta = parse_citygml(zips, ext, work / "buildings.npz")
    log(
        f"  {len(meta)} buildings, {len(tris)} triangles, "
        f"{sum(1 for m in meta if m[3])} with EGID"
    )
    bcent = np.zeros((len(meta), 3))
    np.add.at(bcent, bid, verts[tris[:, 0]])
    bcent /= np.maximum(np.bincount(bid, minlength=len(meta)), 1)[:, None]
    write_json(
        work / "buildings.json",
        [
            dict(
                id=i + 1,
                egid=m[3] or None,
                gml_id=m[0],
                kind=m[1],
                height_m=None if m[2] != m[2] else round(float(m[2]), 2),
                centroid_lv95=[round(float(c), 1) for c in bcent[i]],
            )
            for i, m in enumerate(meta)
        ],
    )

    # class raster at DEM resolution
    shape = dem.shape
    classes = np.full(shape, 1, np.uint8)  # ground
    # vegetation: excess-green on ortho (grass, crowns) ...
    small = np.asarray(Image.fromarray(ortho).resize(shape[::-1], Image.BILINEAR)).astype(float)
    exg = 2 * small[..., 1] - small[..., 0] - small[..., 2]
    veg = exg > 18
    trees, chm = None, None
    if cfg["data"]["sources"]["lidar"].get("enabled", True) and sc["trees"]["enabled"]:
        log("LiDAR ...")
        x, y, z, c = load_lidar_veg(raw, ext)
        log(f"  {len(x)} points, classes {np.unique(c).tolist()}")
        v = c == 3
        trees, chm = find_trees(x[v], y[v], z[v], dem, dres, ext, sc["trees"], ortho, ores)
        log(f"  {len(trees['x'])} trees")
        # ... plus LiDAR canopy (> 1 m above ground)
        chm_up = np.kron(chm, np.ones((int(round(sc["trees"]["chm_resolution_m"] / dres)),) * 2))
        chm_up = chm_up[: shape[0], : shape[1]]
        veg |= chm_up > 1.0
        # water points
        w9 = c == 9
        wr, wc, ok = grid_index(x[w9], y[w9], ext, dres, shape)
        water_lidar = np.zeros(shape, bool)
        water_lidar[wr[ok], wc[ok]] = True
        lidar_level = np.zeros(shape)
        lidar_level[wr[ok], wc[ok]] = z[w9][ok]
    else:
        water_lidar = np.zeros(shape, bool)
        lidar_level = np.zeros(shape)
    classes[veg] = 4
    log("roads ...")
    roads = road_raster(cfg["paths"]["work"], raw, ext, dres, shape, sc["road_buffer_m"])
    classes[roads] = 2
    wcfg = sc["water"]
    near_lake = lake_raster(raw, ext, dres, shape, wcfg["lake_shore_buffer_m"])
    if near_lake is None:
        log("  no lake polygons (run area.py): all terrain at lake level counts as water")
    water = water_mask(dem, dres, lake, near_lake, water_lidar, lidar_level, wcfg)
    classes[water] = 3
    has_water = bool(water.any())
    log(
        "  class shares: "
        + ", ".join(f"{CLASSES[k][0]}={np.mean(classes == k):.1%}" for k in (1, 2, 3, 4))
    )
    lut = np.array([CLASSES[i][1] for i in range(len(CLASSES))], np.uint8)
    Image.fromarray(lut[classes]).save(work / "classes.png")

    np.savez_compressed(
        work / "scene_data.npz",
        dem=dem,
        classes=classes,
        verts=verts,
        tris=tris,
        bcls=bcls,
        bid=bid,
        **({f"tree_{k}": v for k, v in trees.items()} if trees else {}),
    )
    info = dict(
        tile=tile.__dict__,
        ext=ext,
        core=tile.core,
        dem_res=dres,
        ortho_res=ores,
        lake_level=lake,
        has_water=has_water,
        n_buildings=len(meta),
        n_triangles=int(len(tris)),
        n_trees=int(len(trees["x"])) if trees else 0,
        dem_min=float(dem.min()),
        dem_max=float(dem.max()),
        building_kinds={k: int(sum(1 for m in meta if m[1] == k)) for k in {m[1] for m in meta}},
        classes={k: v[0] for k, v in CLASSES.items()},
    )
    write_json(work / "scene_info.json", info)
    return info


# --------------------------------------------------------------------------- overrides
def hex_to_linear(h: str):
    h = h.lstrip("#")
    c = np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def load_overrides(cfg) -> dict:
    import yaml

    f = ROOT / cfg["scene"].get("overrides_file", "overrides.yaml")
    if not f.exists():
        return {}
    data = yaml.safe_load(f.read_text()) or {}
    return {str(k): v for k, v in (data.get("buildings") or {}).items()}


# --------------------------------------------------------------------------- stage B
def assemble_blend(cfg, tile, work: Path):
    import bpy

    d = np.load(work / "scene_data.npz")
    sc = cfg["scene"]
    rng = np.random.default_rng(sc["seed"])
    ext = tile.ext
    cx, cy = tile.cx, tile.cy
    W, H = ext[2] - ext[0], ext[3] - ext[1]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    def uv_from_xy(mesh, xy_local_per_loop):
        u = (xy_local_per_loop[:, 0] + cx - ext[0]) / W
        v = (xy_local_per_loop[:, 1] + cy - ext[1]) / H
        uv = mesh.uv_layers.new(name="plan")
        uv.data.foreach_set("uv", np.column_stack([u, v]).ravel().astype(np.float32))

    def make_obj(name, verts, faces, mesh_cb=None):
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts.tolist() if len(verts) < 1000 else verts, [], faces)
        me.update()
        if mesh_cb:
            mesh_cb(me)
        ob = bpy.data.objects.new(name, me)
        scene.collection.objects.link(ob)
        return ob, me

    def loop_coords(me):
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        li = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", li)
        return co[li]

    ortho_img = bpy.data.images.load(str((work / "ortho.png").resolve()))
    class_img = bpy.data.images.load(str((work / "classes.png").resolve()))
    class_img.colorspace_settings.name = "Non-Color"

    def mat_ortho(name, mask_class, override_attr=None):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = ortho_img
        tex.interpolation = "Cubic"
        tex.extension = "EXTEND"
        uvn = nt.nodes.new("ShaderNodeUVMap")
        uvn.uv_map = "plan"
        nt.links.new(uvn.outputs["UV"], tex.inputs["Vector"])
        if override_attr:  # per-face override colour; its alpha = blend factor
            a = nt.nodes.new("ShaderNodeAttribute")
            a.attribute_name = override_attr
            a.attribute_type = "GEOMETRY"
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            nt.links.new(a.outputs["Alpha"], mix.inputs["Factor"])
            nt.links.new(tex.outputs["Color"], mix.inputs["A"])
            nt.links.new(a.outputs["Color"], mix.inputs["B"])
            nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
        else:
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.9
        m["mask_class"] = mask_class
        return m

    def mat_attr(name, attr, mask_class, roughness=0.8):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_name = attr
        a.attribute_type = "GEOMETRY"
        nt.links.new(a.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = roughness
        m["mask_class"] = mask_class
        return m

    # ---- terrain
    dem = d["dem"].astype(np.float64)
    lake = sc["lake_level_m"]
    under = dem <= lake + 0.2
    dem = np.where(under, np.minimum(dem, lake - 1.0), dem)  # sink under lake plane
    res = sc["terrain_resolution_m"]
    rows, cols = dem.shape
    xs = ext[0] + (np.arange(cols) + 0.5) * res - cx
    ys = ext[3] - (np.arange(rows) + 0.5) * res - cy
    gx, gy = np.meshgrid(xs, ys)
    tv = np.column_stack([gx.ravel(), gy.ravel(), dem.ravel()])
    idx = np.arange(rows * cols).reshape(rows, cols)
    # CCW (seen from above): (r+1,c) -> (r+1,c+1) -> (r,c+1) -> (r,c)
    q = np.column_stack(
        [idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel(), idx[:-1, :-1].ravel()]
    )
    log(f"terrain mesh {len(tv)} verts")
    ob, me = make_obj("terrain", tv, q)
    uv_from_xy(me, loop_coords(me))
    me.materials.append(mat_ortho("terrain_ortho", "terrain"))
    me.shade_smooth()
    # extra uv for the class map (same plan mapping)
    ob["is_terrain"] = True

    # ---- buildings
    bv = d["verts"].copy()
    bv[:, 0] -= cx
    bv[:, 1] -= cy
    tris = d["tris"]
    bcls = d["bcls"]
    bid = d["bid"]
    log(f"building mesh {len(bv)} verts / {len(tris)} tris")
    ob, me = make_obj("buildings", bv, tris)
    uv_from_xy(me, loop_coords(me))
    me.materials.append(mat_ortho("roof_ortho", "roof", override_attr="roof_override"))
    me.materials.append(mat_attr("facade", "facade", "building"))
    me.polygons.foreach_set("material_index", bcls.astype(np.int32))
    pal = np.array(sc["facade_palette"], np.float32)
    nb = int(bid.max()) + 1
    bcol = pal[rng.integers(0, len(pal), nb)] * rng.uniform(0.93, 1.03, (nb, 1)).astype(np.float32)
    # per-building overrides (overrides.yaml, keyed by EGID or gml:id)
    roof_ov = np.zeros((nb, 4), np.float32)  # alpha 0 = keep orthophoto
    blist = json.loads((work / "buildings.json").read_text())
    ov = load_overrides(cfg)
    applied = []
    for b in blist:
        o = ov.get(str(b["egid"])) or ov.get(b["gml_id"])
        if not o:
            continue
        i = b["id"] - 1
        if o.get("facade"):
            bcol[i] = hex_to_linear(o["facade"])
        if o.get("roof"):
            roof_ov[i, :3] = hex_to_linear(o["roof"])
            roof_ov[i, 3] = float(o.get("roof_blend", 1.0))
        applied.append(b["egid"] or b["gml_id"])
    missing = set(ov) - {str(b["egid"]) for b in blist} - {b["gml_id"] for b in blist}
    log(
        f"overrides: {len(applied)} applied"
        + (f", not in this tile: {sorted(missing)}" if missing else "")
    )
    fc = np.column_stack([bcol[bid], np.ones(len(bid), np.float32)])
    attr = me.attributes.new("facade", "FLOAT_COLOR", "FACE")
    attr.data.foreach_set("color", fc.ravel())
    attr = me.attributes.new("roof_override", "FLOAT_COLOR", "FACE")
    attr.data.foreach_set("color", roof_ov[bid].ravel())
    # building id encoded in 24 bits (id = index + 1; 0 = no building) for the ID mask
    k = (bid + 1).astype(np.int64)
    idc = np.column_stack([(k >> 16) & 255, (k >> 8) & 255, k & 255]).astype(np.float32) / 255.0
    attr = me.attributes.new("bid_color", "FLOAT_COLOR", "FACE")
    attr.data.foreach_set("color", np.column_stack([idc, np.ones(len(k), np.float32)]).ravel())
    me.update()

    # ---- trees: low-poly ellipsoid crowns + short trunks, merged into one mesh
    if "tree_x" in d.files and len(d["tree_x"]):
        import bmesh

        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
        sv = np.array([v.co[:] for v in bm.verts])
        sf = np.array([[v.index for v in f.verts] for f in bm.faces])
        bm.free()
        allv, allf, allc = [], [], []
        n = 0
        tg = sc["trees"].get("green_blend", 0.55)
        green = np.array(sc["trees"].get("green", [0.33, 0.47, 0.22]))
        for x_, y_, z_, h_, r_, c_ in zip(
            d["tree_x"], d["tree_y"], d["tree_z"], d["tree_h"], d["tree_r"], d["tree_col"]
        ):
            rz = min(r_ * 1.15, h_ * 0.45)
            ctr = np.array([x_ - cx, y_ - cy, z_ + h_ - rz])
            v = sv * np.array([r_, r_, rz]) + ctr
            allv.append(v)
            allf.append(sf + n)
            n += len(v)
            # DOP is often leaf-off (grey crowns): blend towards a canonical green
            col = np.clip((1 - tg) * np.asarray(c_) + tg * green, 0, 1)
            allc.append(np.tile(np.r_[col, 1.0], (len(sf), 1)))
        tv = np.vstack(allv)
        tf = np.vstack(allf)
        log(f"trees mesh {len(d['tree_x'])} crowns")
        ob, me = make_obj("trees", tv, tf)
        me.materials.append(mat_attr("tree", "crown", "vegetation", 1.0))
        attr = me.attributes.new("crown", "FLOAT_COLOR", "FACE")
        # ortho colours are sRGB; convert to linear for the shader
        cc = np.vstack(allc).astype(np.float32)
        cc[:, :3] = np.where(
            cc[:, :3] <= 0.04045, cc[:, :3] / 12.92, ((cc[:, :3] + 0.055) / 1.055) ** 2.4
        )
        attr.data.foreach_set("color", cc.ravel())
        me.shade_smooth()

    # ---- lake plane (only where there is water in the extent, else skipped)
    info = __import__("json").loads((work / "scene_info.json").read_text())
    if info["has_water"]:
        hw, hh = W / 2, H / 2  # extent only; land (> lake level) hides it elsewhere
        ob, me = make_obj(
            "lake",
            np.array([[-hw, -hh, lake], [hw, -hh, lake], [hw, hh, lake], [-hw, hh, lake]]),
            [[0, 1, 2, 3]],
        )
        m = bpy.data.materials.new("water")
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (0.08, 0.25, 0.45, 1)
        b.inputs["Roughness"].default_value = 0.25
        m["mask_class"] = "water"
        me.materials.append(m)

    scene["tile"] = __import__("json").dumps(info)
    out = work / "scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out.resolve()), compress=True)
    log(f"saved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument(
        "--center", nargs=2, type=float, metavar=("E", "N"), help="override tile centre (LV95)"
    )
    ap.add_argument("--size", type=float, help="override tile size in m (core, without buffer)")
    ap.add_argument("--name", help="override tile name")
    ap.add_argument("--skip-prepare", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.center:
        cfg["tile"]["center_lv95"] = args.center
    if args.size:
        cfg["tile"]["size_m"] = args.size
    if args.name:
        cfg["tile"]["name"] = args.name
    tile = tile_from_config(cfg)
    work = cfg["paths"]["work"] / cfg["tile"]["name"]
    work.mkdir(parents=True, exist_ok=True)
    log(f"tile '{cfg['tile']['name']}' centre E={tile.cx} N={tile.cy}")
    if not args.skip_prepare:
        prepare(cfg, tile, work)
    assemble_blend(cfg, tile, work)


if __name__ == "__main__":
    main()
