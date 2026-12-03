"""Phase 1 – split a map area into scene chunks and build one mesh scene per chunk.

    python pipeline/chunks.py --area wollishofen --list          # grid + building registry
    python pipeline/chunks.py --area wollishofen [--only NAME ...] [--skip-prepare]

* Chunk grid: square cells of `scene.chunks.size_m`, aligned to whole multiples in LV95,
  keeping every cell that touches the render area of pipeline/area.py. Chunk name =
  south-west corner, e.g. 2682000_1243000.
* One origin for the whole area (centre of the grid, snapped to the chunk size), so all
  chunk scenes share one Blender frame (x = E - origin E, y = N - origin N).
* Building registry: all swissBUILDINGS3D buildings of the area get one global ID
  (data/work/areas/<area>/buildings.json). Each building belongs to exactly one chunk:
  the one containing its centroid. A chunk scene holds the mesh faces of its own
  buildings (also where they reach over the chunk edge) and all other faces whose
  centroid lies in the chunk; so every face is in exactly one chunk.
* Per chunk: data/work/areas/<area>/chunks/<name>/ with scene.blend, scene_data.npz,
  buildings.json (global IDs), scene_info.json – same layout as a single tile.
"""

from __future__ import annotations

import argparse
import glob
import math
import sys
import time
from pathlib import Path

import numpy as np
from shapely.geometry import box
from shapely.prepared import prep

sys.path.insert(0, str(Path(__file__).parent))
from common import Tile, load_area, load_config, write_json  # noqa: E402

# written instead of a scene when a chunk has no mesh faces; frames.py and stats.py skip it
EMPTY_MARKER = "empty.json"


def built_chunks(root: Path, chunks: list[dict]) -> list[dict]:
    """Chunks of an area that have a scene, i.e. without the ones marked empty."""
    return [c for c in chunks if not (root / "chunks" / c["name"] / EMPTY_MARKER).exists()]


def chunk_grid(area, size: float) -> list[dict]:
    """Grid cells (aligned to multiples of `size`) that touch the area polygon."""
    x0, y0, x1, y1 = area.bounds
    pa = prep(area)
    cells = []
    for i in range(math.floor(x0 / size), math.ceil(x1 / size)):
        for j in range(math.floor(y0 / size), math.ceil(y1 / size)):
            core = (i * size, j * size, (i + 1) * size, (j + 1) * size)
            if pa.intersects(box(*core)):
                cells.append({"name": chunk_name(core[0], core[1]), "core": core})
    return cells


def chunk_name(x: float, y: float) -> str:
    return f"{int(x)}_{int(y)}"


def owner_names(xy: np.ndarray, size: float) -> list[str]:
    """Name of the chunk containing each point (N, 2)."""
    c = np.floor(xy / size) * size
    return [chunk_name(x, y) for x, y in c]


def grid_origin(chunks: list[dict], size: float) -> tuple[float, float]:
    x0 = min(c["core"][0] for c in chunks)
    y0 = min(c["core"][1] for c in chunks)
    x1 = max(c["core"][2] for c in chunks)
    y1 = max(c["core"][3] for c in chunks)
    return (round((x0 + x1) / 2 / size) * size, round((y0 + y1) / 2 / size) * size)


# Written while building a mesh chunk, never read when rendering: the per-tile texture
# copies (merged into atlas.jpg), Blender's backup of the scene and the orthophoto drape
# (only the LOD2 path uses it). Together ~60 % of a chunk.
PRUNABLE = ("mesh_tex", "scene.blend1", "ortho.png")


def prune_chunk(work: Path) -> int:
    """Delete the PRUNABLE intermediates of a built chunk; returns the bytes freed."""
    freed = 0
    for name in PRUNABLE:
        p = work / name
        if p.is_dir():
            for f in p.iterdir():
                freed += f.stat().st_size
                f.unlink()
            p.rmdir()
        elif p.exists():
            freed += p.stat().st_size
            p.unlink()
    return freed


def subset_buildings(verts, tris, cls, bid, meta, keep_ids: np.ndarray):
    """swissBUILDINGS3D arrays reduced to the buildings `keep_ids` (0-based, sorted);
    building index i of the result is keep_ids[i]."""
    m = np.isin(bid, keep_ids)
    t = tris[m]
    used, inv = np.unique(t, return_inverse=True)
    return (
        verts[used],
        inv.reshape(-1, 3),
        cls[m],
        np.searchsorted(keep_ids, bid[m]).astype(np.int32),
        np.array([tuple(meta[i]) for i in keep_ids], dtype=object).reshape(-1, 4),
    )


def building_bboxes(verts, tris, bid, n):
    """Plan bbox (x0, y0, x1, y1) per building."""
    tx, ty = verts[tris, 0], verts[tris, 1]  # (M, 3) per triangle corner
    bb = np.empty((n, 4))
    bb[:, :2], bb[:, 2:] = np.inf, -np.inf
    np.minimum.at(bb[:, 0], bid, tx.min(1))
    np.minimum.at(bb[:, 1], bid, ty.min(1))
    np.maximum.at(bb[:, 2], bid, tx.max(1))
    np.maximum.at(bb[:, 3], bid, ty.max(1))
    return bb


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config")
    ap.add_argument("--area", help="area key in config.yaml (default: areas.default)")
    ap.add_argument("--list", action="store_true", help="grid + registry only, build nothing")
    ap.add_argument("--only", nargs="*", help="build only these chunks")
    ap.add_argument("--skip-prepare", action="store_true")
    ap.add_argument(
        "--prune", action="store_true", help="delete intermediates not needed for rendering"
    )
    args = ap.parse_args()

    from build_mesh_scene import EmptyChunk, build
    from build_scene import log, parse_citygml

    cfg = load_config(args.config)
    name = args.area or cfg["areas"]["default"]
    ccfg = cfg["scene"]["chunks"]
    size, buf = float(ccfg["size_m"]), float(ccfg["buffer_m"])
    root = cfg["paths"]["work"] / "areas" / name
    area = load_area(cfg, name)
    chunks = chunk_grid(area, size)
    origin = grid_origin(chunks, size)
    names = {c["name"] for c in chunks}
    log(f"area '{name}': {len(chunks)} chunks of {size:.0f} m, origin {origin}")

    # ---- building registry (global IDs, one owner chunk each)
    gx0 = min(c["core"][0] for c in chunks) - buf
    gy0 = min(c["core"][1] for c in chunks) - buf
    gx1 = max(c["core"][2] for c in chunks) + buf
    gy1 = max(c["core"][3] for c in chunks) + buf
    zips = sorted(glob.glob(str(cfg["paths"]["raw"] / "buildings" / "*.citygml.zip")))
    verts, tris, bcls, bid, meta = parse_citygml(zips, (gx0, gy0, gx1, gy1), root / "buildings.npz")
    n = len(meta)
    cent = np.zeros((n, 3))
    np.add.at(cent, bid, verts[tris[:, 0]])
    cent /= np.maximum(np.bincount(bid, minlength=n), 1)[:, None]
    owner = owner_names(cent[:, :2], size)
    owner = [o if o in names else None for o in owner]
    bb = building_bboxes(verts, tris, bid, n)
    registry = [
        dict(
            id=i + 1,
            egid=m[3] or None,
            gml_id=m[0],
            kind=m[1],
            height_m=None if m[2] != m[2] else round(float(m[2]), 2),
            centroid_lv95=[round(float(c), 1) for c in cent[i]],
            chunk=owner[i],
        )
        for i, m in enumerate(meta)
    ]
    write_json(root / "buildings.json", registry)
    for c in chunks:
        x0, y0, x1, y1 = c["core"]
        c["ext"] = (x0 - buf, y0 - buf, x1 + buf, y1 + buf)
        c["n_buildings"] = sum(1 for o in owner if o == c["name"])
        # owned buildings reaching beyond the chunk buffer get cut off
        mine = np.array([o == c["name"] for o in owner])
        c["n_over_buffer"] = int(
            (
                mine
                & (
                    (bb[:, 0] < c["ext"][0])
                    | (bb[:, 1] < c["ext"][1])
                    | (bb[:, 2] > c["ext"][2])
                    | (bb[:, 3] > c["ext"][3])
                )
            ).sum()
        )
    write_json(
        root / "chunks.json",
        dict(area=name, size_m=size, buffer_m=buf, origin_lv95=origin, chunks=chunks),
    )
    log(
        f"registry: {n} buildings, {sum(o is not None for o in owner)} owned by a chunk; "
        f"-> {root / 'chunks.json'}"
    )
    for c in chunks:
        warn = f", {c['n_over_buffer']} reach over the buffer" if c["n_over_buffer"] else ""
        print(f"  {c['name']}: {c['n_buildings']} buildings{warn}")
    if args.list:
        return

    # ---- build the chunks
    todo = [c for c in chunks if not args.only or c["name"] in args.only]
    pinned = cfg["areas"][name].get("height_offset_m", cfg["scene"]["mesh"].get("height_offset_m"))
    if pinned is None:
        log("warning: no height_offset_m pinned for this area – chunks may not match in height")
    for k, c in enumerate(todo, 1):
        t0 = time.time()
        log(f"=== chunk {k}/{len(todo)}: {c['name']}")
        work = root / "chunks" / c["name"]
        work.mkdir(parents=True, exist_ok=True)
        x0, y0, x1, y1 = c["ext"]
        touch = np.flatnonzero(
            (bb[:, 0] < x1) & (bb[:, 2] > x0) & (bb[:, 1] < y1) & (bb[:, 3] > y0)
        )
        sv, st, sc, sb, sm = subset_buildings(verts, tris, bcls, bid, meta, touch)
        # cache read by prepare() -> parse_citygml(); gid maps local -> global ID
        np.savez_compressed(
            work / "buildings.npz", verts=sv, tris=st, cls=sc, bid=sb, meta=sm, gid=touch + 1
        )
        cx, cy = (c["core"][0] + c["core"][2]) / 2, (c["core"][1] + c["core"][3]) / 2
        tile = Tile(cx, cy, size, buf)
        chunk = dict(
            name=c["name"],
            core=c["core"],
            origin=origin,
            gid=touch + 1,
            owned=np.array([owner[i] == c["name"] for i in touch], bool),
            height_offset_m=pinned,
        )
        (work / EMPTY_MARKER).unlink(missing_ok=True)
        try:
            info = build(cfg, tile, work, args.skip_prepare, chunk)
        except EmptyChunk as e:
            write_json(work / EMPTY_MARKER, {"reason": str(e)})
            log(f"chunk {c['name']} skipped: {e} (outside the mesh coverage)")
            continue
        write_json(work / "buildings.json", [registry[i] for i in touch])
        if args.prune:
            freed = prune_chunk(work)
            log(f"pruned {freed / 1e6:.0f} MB of intermediates")
        log(
            f"chunk {c['name']} done in {time.time() - t0:.0f} s, "
            f"height offset estimate {info['height_offset_estimate_m']:.2f} m"
        )


if __name__ == "__main__":
    main()
