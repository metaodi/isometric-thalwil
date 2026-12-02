"""Step 2 (mesh variant) – build a tile scene from a textured 3D mesh (3D Tiles b3dm).

Same outputs as build_scene.py (data/work/<tile>/scene.blend + scene_data.npz,
buildings.json, classes.png, scene_info.json), so render.py works unchanged, but the
visible geometry is the photogrammetric mesh instead of LOD2 + orthophoto drape.

* b3dm/glTF tiles from data/raw/mesh/tiles (pipeline/mesh_index.py fetch) are parsed
  with numpy: POSITION, TEXCOORD_0, indices, JPEG texture, node matrix (y-up -> ECEF).
* ECEF -> LV95 (EPSG:4978 -> 2056). Heights come out ellipsoidal; the offset to LN02
  is estimated against swissALTI3D (median of mesh-minus-DEM on ground faces).
* Every face is classified for the mask / ID passes using swisstopo data:
  swissBUILDINGS3D footprints (building id, roof vs. wall by normal), height above
  swissALTI3D (> veg_min_height_m and not building -> vegetation), else the plan class
  raster (ground / road / water / vegetation).
* Material: unlit (emission) photo texture, as published; the mesh has baked lighting.

    python pipeline/build_mesh_scene.py --center 2682662 1244681 --name zh_wollishofen

For a whole map area, pipeline/chunks.py calls build() once per chunk with a shared
origin, global building IDs and face ownership (each face in exactly one chunk).
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from atlas import atlas_uv, build_atlas  # noqa: E402
from build_scene import CLASSES, log, prepare  # noqa: E402
from common import load_config, tile_from_config, write_json  # noqa: E402


class EmptyChunk(Exception):
    """The chunk's core has no mesh faces (outside the mesh coverage)."""


def mesh_footprint(V: np.ndarray, cell: float) -> dict:
    """Occupied cells (LV95 cell indices ix = floor(E / cell), iy likewise) of a vertex
    cloud with the height range per cell."""
    ix = np.floor(V[:, 0] / cell).astype(np.int64)
    iy = np.floor(V[:, 1] / cell).astype(np.int64)
    keys, inv = np.unique(np.c_[ix, iy], axis=0, return_inverse=True)
    inv = inv.ravel()
    zmin = np.full(len(keys), np.inf)
    zmax = np.full(len(keys), -np.inf)
    np.minimum.at(zmin, inv, V[:, 2])
    np.maximum.at(zmax, inv, V[:, 2])
    return dict(ix=keys[:, 0], iy=keys[:, 1], zmin=zmin, zmax=zmax)


GL_TYPES = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def parse_b3dm(path: Path):
    """Yield (positions_ecef (N,3), uv (N,2), tris (M,3), jpeg bytes) per primitive."""
    b = path.read_bytes()
    magic, _, _, ftj, ftb, btj, btb = struct.unpack("<4sIIIIII", b[:28])
    if magic != b"b3dm":
        raise ValueError(f"{path}: not b3dm")
    ft = json.loads(b[28 : 28 + ftj]) if ftj else {}
    rtc = np.array(ft.get("RTC_CENTER", [0, 0, 0]), float)
    glb = b[28 + ftj + ftb + btj + btb :]
    clen, _ = struct.unpack("<II", glb[12:20])
    g = json.loads(glb[20 : 20 + clen])
    bin_off = 20 + clen + 8
    binary = glb[bin_off:]

    def acc(i):
        a = g["accessors"][i]
        bv = g["bufferViews"][a["bufferView"]]
        n = NCOMP[a["type"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        arr = np.frombuffer(binary, GL_TYPES[a["componentType"]], a["count"] * n, start)
        return arr.reshape(a["count"], n) if n > 1 else arr

    def world_matrices():
        mats = {}

        def walk(i, parent):
            nd = g["nodes"][i]
            m = np.array(nd["matrix"], float).reshape(4, 4).T if "matrix" in nd else np.eye(4)
            w = parent @ m
            mats[i] = w
            for c in nd.get("children", []):
                walk(c, w)

        roots = g["scenes"][g.get("scene", 0)]["nodes"]
        for r in roots:
            walk(r, np.eye(4))
        return mats

    mats = world_matrices()
    for ni, nd in enumerate(g["nodes"]):
        if "mesh" not in nd:
            continue
        w = mats[ni]
        for prim in g["meshes"][nd["mesh"]]["primitives"]:
            pos = acc(prim["attributes"]["POSITION"]).astype(np.float64)
            uv = acc(prim["attributes"]["TEXCOORD_0"]).astype(np.float32)
            idx = acc(prim["indices"]).astype(np.int64).reshape(-1, 3)
            gw = (np.c_[pos, np.ones(len(pos))] @ w.T)[:, :3]
            # 3D Tiles: glTF is y-up; Cesium rotates to z-up ECEF: (x, y, z) -> (x, -z, y)
            ecef = np.c_[gw[:, 0], -gw[:, 2], gw[:, 1]] + rtc
            mat = g["materials"][prim["material"]]
            tex = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            img = g["images"][g["textures"][tex]["source"]]
            bv = g["bufferViews"][img["bufferView"]]
            jpeg = binary[bv.get("byteOffset", 0) : bv.get("byteOffset", 0) + bv["byteLength"]]
            yield ecef, uv, idx, jpeg


def building_raster(verts, tris, bid, ext, res):
    """Top-down building-id raster (id = index + 1) from swissBUILDINGS3D triangles."""
    w = int(round((ext[2] - ext[0]) / res))
    h = int(round((ext[3] - ext[1]) / res))
    im = Image.new("I", (w, h), 0)
    dr = ImageDraw.Draw(im)
    for t, k in zip(tris, bid):
        p = verts[t]
        xy = [((x - ext[0]) / res, (ext[3] - y) / res) for x, y in p[:, :2]]
        dr.polygon(xy, fill=int(k) + 1)
    return np.array(im, np.int32)


def build(cfg: dict, tile, work: Path, skip_prepare: bool = False, chunk: dict | None = None):
    """Build work/scene.blend for one tile, or for one chunk of an area.

    chunk (from chunks.py): name, core (x0, y0, x1, y1), origin (E, N), gid (global
    building id per local building, 0-based local index -> id), owned (bool per local
    building), height_offset_m (None = estimate). Faces outside the chunk are dropped:
    building faces belong to the chunk that owns the building, all other faces to the
    chunk whose core contains their centroid.
    """
    work.mkdir(parents=True, exist_ok=True)
    mcfg = cfg["data"]["mesh"]
    ext = tile.ext
    name = chunk["name"] if chunk else cfg["tile"]["name"]
    log(f"mesh scene '{name}' centre E={tile.cx} N={tile.cy}")

    # swisstopo layers for classes / ids / terrain (same as the LOD2 pipeline)
    if not skip_prepare:
        prepare(cfg, tile, work)
    d = np.load(work / "scene_data.npz")
    dem, classes = d["dem"], d["classes"]
    dres = cfg["scene"]["terrain_resolution_m"]

    # ---- mesh tiles
    index = json.loads((cfg["paths"]["raw"] / "mesh" / "index.json").read_text())
    x0, y0, x1, y1 = ext
    sel = [
        t
        for t in index["tiles"]
        if t["level"] == mcfg["level"]
        and t["bbox_lv95"][0] < x1
        and t["bbox_lv95"][2] > x0
        and t["bbox_lv95"][1] < y1
        and t["bbox_lv95"][3] > y0
    ]
    to_lv95 = Transformer.from_crs(4978, 4979, always_xy=True)
    to_ch = Transformer.from_crs(4326, 2056, always_xy=True)
    tdir = cfg["paths"]["raw"] / "mesh" / "tiles"
    if chunk:  # area edge: tiles outside the render area were not fetched
        have = [t for t in sel if (tdir / t["name"].replace(" ", "_")).exists()]
        if len(have) < len(sel):
            log(f"  {len(sel) - len(have)} mesh tiles not fetched (outside the area) – skipped")
        sel = have
    tex_dir = work / "mesh_tex"
    tex_dir.mkdir(exist_ok=True)
    V, UV, F, MI, texfiles = [], [], [], [], []
    nv = 0
    for t in sel:
        p = tdir / t["name"].replace(" ", "_")
        if not p.exists():
            raise SystemExit(f"missing mesh tile {p} – run mesh_index.py fetch")
        for ecef, uv, idx, jpeg in parse_b3dm(p):
            lon, lat, h = to_lv95.transform(ecef[:, 0], ecef[:, 1], ecef[:, 2])
            e, n = to_ch.transform(lon, lat)
            V.append(np.c_[e, n, h])
            UV.append(uv)
            F.append(idx + nv)
            MI.append(np.full(len(idx), len(texfiles), np.int32))
            nv += len(e)
            tf = tex_dir / f"{len(texfiles):05d}.jpg"
            if not tf.exists():
                tf.write_bytes(jpeg)
            texfiles.append(tf)
    if not V:
        raise SystemExit(f"'{name}': no mesh tiles in the extent – nothing to build")
    V = np.vstack(V)
    UV = np.vstack(UV)
    F = np.vstack(F)
    MI = np.concatenate(MI)
    log(f"mesh: {len(sel)} tiles, {len(V)} vertices, {len(F)} triangles, {len(texfiles)} textures")

    # ---- ellipsoidal -> LN02 offset, from faces near the DEM
    def dem_at(x, y):
        c = np.clip(((x - ext[0]) / dres).astype(int), 0, dem.shape[1] - 1)
        r = np.clip(((ext[3] - y) / dres).astype(int), 0, dem.shape[0] - 1)
        inside = (x >= ext[0]) & (x < ext[2]) & (y >= ext[1]) & (y < ext[3])
        return dem[r, c], inside

    g, inside = dem_at(V[:, 0], V[:, 1])
    diff = (V[:, 2] - g)[inside]
    # ground vertices: the lowest mode of the difference distribution
    lo = np.percentile(diff, 30)
    offset_est = float(np.median(diff[diff <= lo]))
    pinned = (chunk or {}).get("height_offset_m")
    offset = offset_est if pinned is None else float(pinned)
    V[:, 2] -= offset
    log(f"height offset ellipsoid->LN02: {offset:.2f} m (estimated here {offset_est:.2f} m)")

    # ---- per-face classification
    cent = V[F].mean(axis=1)
    nrm = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    nz = np.abs(nrm[:, 2]) / np.maximum(np.linalg.norm(nrm, axis=1), 1e-9)
    gz, _ = dem_at(cent[:, 0], cent[:, 1])
    above = cent[:, 2] - gz
    bres = 0.25
    braster = building_raster(d["verts"], d["tris"], d["bid"], ext, bres)
    braster = ndimage.grey_dilation(braster, size=3)  # ~0.5 m tolerance for facades
    bc = np.clip(((cent[:, 0] - ext[0]) / bres).astype(int), 0, braster.shape[1] - 1)
    br = np.clip(((ext[3] - cent[:, 1]) / bres).astype(int), 0, braster.shape[0] - 1)
    fbid = braster[br, bc]
    cc = np.clip(((cent[:, 0] - ext[0]) / dres).astype(int), 0, classes.shape[1] - 1)
    cr = np.clip(((ext[3] - cent[:, 1]) / dres).astype(int), 0, classes.shape[0] - 1)
    fcls = classes[cr, cc].astype(np.int32)  # 1 ground, 2 road, 3 water, 4 veg
    vmin = cfg["scene"].get("mesh", {}).get("veg_min_height_m", 2.0)
    is_bld = (fbid > 0) & (above > 1.0)
    fcls = np.where(~is_bld & (above > vmin), 4, fcls)
    fcls = np.where(is_bld, np.where(nz > 0.5, 6, 5), fcls)
    fbid = np.where(is_bld, fbid, 0)
    if chunk:
        gid = np.r_[0, chunk["gid"]]  # raster value k = local index + 1
        owned = np.r_[False, chunk["owned"]]
        x0c, y0c, x1c, y1c = chunk["core"]
        in_core = (
            (cent[:, 0] >= x0c) & (cent[:, 0] < x1c) & (cent[:, 1] >= y0c) & (cent[:, 1] < y1c)
        )
        keep = np.where(is_bld, owned[fbid], in_core)
        F, MI, fcls = F[keep], MI[keep], fcls[keep]
        fbid = gid[fbid[keep]]
        used, F = np.unique(F, return_inverse=True)
        F = F.reshape(-1, 3)
        V, UV = V[used], UV[used]
        tex_used, MI = np.unique(MI, return_inverse=True)
        MI = MI.astype(np.int32)
        texfiles = [texfiles[i] for i in tex_used]
        log(f"chunk faces kept: {keep.sum()} of {len(keep)}, {len(texfiles)} textures")
        if not keep.any():
            raise EmptyChunk(f"no mesh faces in the core of chunk {chunk['name']}")
    log(
        "face classes: "
        + ", ".join(f"{CLASSES[k][0]}={np.mean(fcls == k):.1%}" for k in range(1, 7))
    )

    # ---- texture atlas (one image per scene) and mesh footprint
    mc = cfg["scene"].get("mesh", {})
    imgs = [np.asarray(Image.open(tf).convert("RGB")) for tf in texfiles]
    atlas, pos = build_atlas(imgs, mc.get("atlas_gutter_px", 2))
    vtex = np.zeros(len(V), np.int64)
    vtex[F.ravel()] = np.repeat(MI, 3)
    sizes = [(im.shape[1], im.shape[0]) for im in imgs]
    UVa = atlas_uv(UV, vtex, pos, sizes, atlas.shape[1], atlas.shape[0])
    atlas_path = work / "atlas.jpg"
    Image.fromarray(atlas).save(atlas_path, quality=mc.get("atlas_jpeg_quality", 95))
    log(f"atlas: {len(imgs)} textures -> {atlas.shape[1]}x{atlas.shape[0]} px")
    del imgs, atlas
    cell = mc.get("footprint_cell_m", 25)
    fp = mesh_footprint(V, cell)
    np.savez_compressed(work / "footprint.npz", cell_m=cell, **fp)

    # ---- Blender scene
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    ox, oy = chunk["origin"] if chunk else (tile.cx, tile.cy)
    Vl = V.copy()
    Vl[:, 0] -= ox
    Vl[:, 1] -= oy
    me = bpy.data.meshes.new(f"mesh_{name}" if chunk else "mesh")
    me.from_pydata(Vl, [], F)
    me.update()
    li = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", li)
    uvl = me.uv_layers.new(name="photo")
    uvl.data.foreach_set("uv", UVa[li].ravel().astype(np.float32))
    ob = bpy.data.objects.new(me.name, me)
    scene.collection.objects.link(ob)
    m = bpy.data.materials.new(f"{name}_atlas" if chunk else "atlas")
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(atlas_path.resolve()))
    tex.image.name = f"{name}_atlas" if chunk else "atlas"
    tex.extension = "EXTEND"
    uvn = nt.nodes.new("ShaderNodeUVMap")
    uvn.uv_map = "photo"
    nt.links.new(uvn.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    m["mask_class"] = "mesh"
    me.materials.append(m)
    pal = np.array([CLASSES[i][1] for i in range(len(CLASSES))], np.float32) / 255.0
    a = me.attributes.new("class_color", "FLOAT_COLOR", "FACE")
    a.data.foreach_set("color", np.c_[pal[fcls], np.ones(len(fcls), np.float32)].ravel())
    k = fbid.astype(np.int64)
    idc = np.c_[(k >> 16) & 255, (k >> 8) & 255, k & 255].astype(np.float32) / 255.0
    a = me.attributes.new("bid_color", "FLOAT_COLOR", "FACE")
    a.data.foreach_set("color", np.c_[idc, np.ones(len(k), np.float32)].ravel())
    me.update()

    info = json.loads((work / "scene_info.json").read_text())
    info.update(
        source="mesh",
        mesh_tiles=len(sel),
        mesh_triangles=int(len(F)),
        height_offset_m=offset,
        mesh_level=mcfg["level"],
        height_offset_estimate_m=offset_est,
        origin_lv95=[ox, oy],
        mesh_textures=len(texfiles),
        mesh_zmin=float(V[:, 2].min()),
        mesh_zmax=float(V[:, 2].max()),
        **({"chunk": chunk["name"], "chunk_core": chunk["core"]} if chunk else {}),
    )
    write_json(work / "scene_info.json", info)
    scene["tile"] = json.dumps(info)
    bpy.ops.wm.save_as_mainfile(filepath=str((work / "scene.blend").resolve()), compress=True)
    log(f"saved {work / 'scene.blend'}")
    return info


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config")
    ap.add_argument("--center", nargs=2, type=float, metavar=("E", "N"))
    ap.add_argument("--size", type=float, help="override tile size in m (core, without buffer)")
    ap.add_argument("--name")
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
    build(cfg, tile, cfg["paths"]["work"] / cfg["tile"]["name"], args.skip_prepare)


if __name__ == "__main__":
    main()
