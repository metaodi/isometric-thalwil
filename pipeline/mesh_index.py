"""Index and partial download of a 3D Tiles archive served as one big ZIP over HTTP.

The Stadt Zürich 3D mesh (CC0) is published as a single 38 GB ZIP of 3D Tiles
(b3dm, ~400k files). The server supports HTTP range requests, so this module
reads the ZIP's central directory and the tileset JSONs remotely, builds an index
(tile -> LV95 bbox, height range, geometric error, level, ZIP offset) and then
downloads only the b3dm tiles needed for an area at a chosen level.

    python pipeline/mesh_index.py index                 # once: data/raw/mesh/index.json
    python pipeline/mesh_index.py fetch --center E N    # tiles for the tile extent
    python pipeline/mesh_index.py fetch --area wollishofen [--dry-run]

Downloaded b3dm files are stored unmodified under data/raw/mesh/tiles/. With --area,
only tiles whose bbox touches the render area of pipeline/area.py are fetched, and
the list is written to data/raw/manifests/<area>_mesh.json.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).parent))
from common import load_area, load_config, tile_from_config, write_json  # noqa: E402

UA = {"User-Agent": "isometric-zurich-pipeline/0.1"}


class HTTPRangeFile(io.RawIOBase):
    """Minimal seekable read-only file over HTTP range requests."""

    def __init__(self, url: str):
        self.url, self.pos, self.s = url, 0, requests.Session()
        self.s.headers.update(UA)
        self.size = int(self.s.head(url, timeout=60).headers["content-length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
        r.raise_for_status()
        n = len(r.content)
        b[:n] = r.content
        self.pos += n
        return n


def read_member(session: requests.Session, url: str, entry: dict) -> bytes:
    """Read one ZIP member by its local-header offset (two range requests)."""
    off = entry["offset"]
    h = session.get(url, headers={"Range": f"bytes={off}-{off + 29}"}, timeout=60).content
    nlen = int.from_bytes(h[26:28], "little")
    elen = int.from_bytes(h[28:30], "little")
    start = off + 30 + nlen + elen
    data = session.get(
        url, headers={"Range": f"bytes={start}-{start + entry['csize'] - 1}"}, timeout=300
    ).content
    if len(data) != entry["csize"]:
        raise OSError(f"short read for {entry['name']}")
    return zlib.decompress(data, -15) if entry["method"] == 8 else data


def build_index(url: str, out: Path) -> None:
    f = HTTPRangeFile(url)
    z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 20))
    members = {
        i.filename: dict(
            name=i.filename,
            size=i.file_size,
            csize=i.compress_size,
            offset=i.header_offset,
            method=i.compress_type,
        )
        for i in z.infolist()
        if not i.is_dir()
    }
    print(f"{len(members)} members in archive")
    s = requests.Session()
    s.headers.update(UA)
    to_lv95 = Transformer.from_crs(4326, 2056, always_xy=True)
    tiles = []

    def walk(node, base_dir, parent_ge):
        ge = node.get("geometricError", parent_ge)
        c = node.get("content")
        if c:
            uri = c.get("uri") or c.get("url")
            path = f"{base_dir}/{uri}".replace("/./", "/")
            if uri.endswith(".json"):
                todo.append(path)
            elif path in members and uri.endswith(".b3dm"):
                w, so, e, n, hmin, hmax = node["boundingVolume"]["region"]
                xs, ys = zip(
                    *[
                        to_lv95.transform(math.degrees(lo), math.degrees(la))
                        for lo in (w, e)
                        for la in (so, n)
                    ]
                )
                m = members[path]
                tiles.append(
                    dict(
                        name=path,
                        level=(
                            int(uri.rsplit("/", 1)[-1].split("-")[0])
                            if uri.rsplit("/", 1)[-1].split("-")[0].isdigit()
                            else -1
                        ),
                        geometric_error=ge,
                        bbox_lv95=[min(xs), min(ys), max(xs), max(ys)],
                        h_ellipsoid=[hmin, hmax],
                        size=m["size"],
                        csize=m["csize"],
                        offset=m["offset"],
                        method=m["method"],
                    )
                )
        for ch in node.get("children", []):
            walk(ch, base_dir, ge)

    todo = [n for n in members if n.endswith("/tileset.json")]
    seen = set()
    while todo:
        batch = [p for p in todo if p not in seen]
        todo = []
        seen.update(batch)
        with ThreadPoolExecutor(8) as ex:
            docs = list(ex.map(lambda p: (p, json.loads(read_member(s, url, members[p]))), batch))
        for p, t in docs:
            walk(t["root"], p.rsplit("/", 1)[0], t.get("geometricError"))
        print(f"  read {len(seen)} tilesets, {len(tiles)} tiles so far")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(url=url, tiles=tiles)))
    print("index ->", out)


def select(index: dict, ext, level: int, area=None) -> list[dict]:
    """Tiles of one level whose bbox overlaps `ext` and, if given, the area polygon."""
    x0, y0, x1, y1 = ext
    sel = [
        t
        for t in index["tiles"]
        if t["level"] == level
        and t["bbox_lv95"][0] < x1
        and t["bbox_lv95"][2] > x0
        and t["bbox_lv95"][1] < y1
        and t["bbox_lv95"][3] > y0
    ]
    if area is not None:
        from shapely.geometry import box
        from shapely.prepared import prep

        pa = prep(area)
        sel = [t for t in sel if pa.intersects(box(*t["bbox_lv95"]))]
    return sel


def fetch(index: dict, tiles: list[dict], dest: Path) -> list[Path]:
    s = requests.Session()
    s.headers.update(UA)
    dest.mkdir(parents=True, exist_ok=True)

    def one(t):
        p = dest / t["name"].replace(" ", "_")
        if p.exists() and p.stat().st_size == t["size"]:
            return p
        p.parent.mkdir(parents=True, exist_ok=True)
        data = read_member(s, index["url"], t)
        tmp = p.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.rename(p)
        return p

    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(one, tiles))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("cmd", choices=["index", "fetch"])
    ap.add_argument("--config")
    ap.add_argument("--center", nargs=2, type=float, metavar=("E", "N"))
    ap.add_argument("--size", type=float, help="override tile size in m (core, without buffer)")
    ap.add_argument("--level", type=int)
    ap.add_argument("--area", help="map area from pipeline/area.py instead of a tile")
    ap.add_argument("--dry-run", action="store_true", help="count tiles and MB only")
    args = ap.parse_args()
    cfg = load_config(args.config)
    mcfg = cfg["data"]["mesh"]
    root = cfg["paths"]["raw"] / "mesh"
    if args.cmd == "index":
        build_index(mcfg["url"], root / "index.json")
        return
    if args.area:
        area = load_area(cfg, args.area)
        ext = area.bounds
    else:
        if args.center:
            cfg["tile"]["center_lv95"] = args.center
        if args.size:
            cfg["tile"]["size_m"] = args.size
        area, ext = None, tile_from_config(cfg).ext
    index = json.loads((root / "index.json").read_text())
    level = args.level if args.level is not None else mcfg["level"]
    sel = select(index, ext, level, area)
    tdir = root / "tiles"
    todo = [t for t in sel if not (tdir / t["name"].replace(" ", "_")).exists()]
    mb = sum(t["csize"] for t in sel) / 1e6
    mb_todo = sum(t["csize"] for t in todo) / 1e6
    print(f"extent {ext}: {len(sel)} tiles at level {level}, {mb:.1f} MB ({mb_todo:.1f} MB new)")
    if args.dry_run:
        return
    paths = fetch(index, sel, tdir)
    print(f"{len(paths)} tiles in {tdir}")
    if args.area:
        mpath = cfg["paths"]["raw"] / "manifests" / f"{args.area}_mesh.json"
        write_json(
            mpath,
            {
                "area": args.area,
                "level": level,
                "extent_lv95": ext,
                "url": index["url"],
                "tiles": [
                    {"name": t["name"], "bbox_lv95": t["bbox_lv95"], "size": t["size"]} for t in sel
                ],
            },
        )
        print("manifest ->", mpath)


if __name__ == "__main__":
    main()
