"""Step 1 – download the swisstopo tiles intersecting the tile bbox (+buffer).

Queries the STAC API for each source in config.yaml, keeps the newest item per
spatial tile (or a pinned year), and downloads the matching asset into
data/raw/<source>/. Existing files with the right size are skipped. Raw files
are never modified. A manifest is written to data/raw/manifest.json.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent))
from common import load_config, tile_from_config, write_json  # noqa: E402

UA = {"User-Agent": "isometric-zurich-pipeline/0.1"}


def stac_items(root: str, collection: str, bbox_wgs84) -> list[dict]:
    url = f"{root}/collections/{collection}/items"
    params = {"bbox": ",".join(f"{v:.6f}" for v in bbox_wgs84), "limit": 100}
    items = []
    while url:
        r = requests.get(url, params=params, headers=UA, timeout=60)
        r.raise_for_status()
        d = r.json()
        items += d["features"]
        url = next((lk["href"] for lk in d.get("links", []) if lk["rel"] == "next"), None)
        params = None  # next link already carries the query
    return items


def spatial_key(item_id: str) -> str:
    """Item ids look like <name>_<year>_<tile>; strip the year to group versions."""
    return re.sub(r"_(\d{4})(?=[_-]|$)", "", item_id, count=1)


def select(items: list[dict], src: dict) -> list[tuple[dict, str, dict]]:
    groups = defaultdict(list)
    for it in items:
        if src.get("item_regex") and not re.search(src["item_regex"], it["id"]):
            continue
        if src.get("year") and not it["properties"]["datetime"].startswith(str(src["year"])):
            continue
        assets = [(k, a) for k, a in it["assets"].items() if re.search(src["asset_regex"], k)]
        if not assets:
            continue
        groups[spatial_key(it["id"])].append((it, *assets[0]))
    # newest per spatial tile
    return [max(g, key=lambda t: t[0]["properties"]["datetime"]) for g in groups.values()]


def download(url: str, dest: Path, size: int | None) -> None:
    if dest.exists() and (size is None or dest.stat().st_size == size):
        print(f"  = {dest.name} (cached)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, headers=UA, timeout=120) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            tmp.rename(dest)
            print(f"  + {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
            return
        except requests.RequestException as e:
            wait = 2 ** (attempt + 1)
            print(f"  ! {e} – retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"failed to download {url}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--only", nargs="*", help="subset of sources to fetch")
    ap.add_argument(
        "--center", nargs=2, type=float, metavar=("E", "N"), help="override tile centre (LV95)"
    )
    ap.add_argument("--size", type=float, help="override tile size in m (core, without buffer)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.center:
        cfg["tile"]["center_lv95"] = args.center
    if args.size:
        cfg["tile"]["size_m"] = args.size
    tile = tile_from_config(cfg)
    bbox = tile.ext_wgs84()
    print(f"tile centre LV95 E={tile.cx} N={tile.cy}; extent {tile.ext}")
    raw = cfg["paths"]["raw"]
    manifest = {"tile": tile.__dict__, "extent_lv95": tile.ext, "sources": {}}

    for name, src in cfg["data"]["sources"].items():
        if args.only and name not in args.only:
            continue
        if src.get("enabled", True) is False:
            print(f"[{name}] disabled")
            continue
        items = stac_items(cfg["data"]["stac_root"], src["collection"], bbox)
        chosen = select(items, src)
        print(f"[{name}] {src['collection']}: {len(items)} items, {len(chosen)} selected")
        (raw / name).mkdir(parents=True, exist_ok=True)
        files = []
        for it, key, asset in sorted(chosen, key=lambda t: t[1]):
            dest = raw / name / key
            head = requests.head(asset["href"], headers=UA, timeout=60)
            size = int(head.headers.get("content-length", 0)) or None
            download(asset["href"], dest, size)
            files.append(
                {
                    "item": it["id"],
                    "datetime": it["properties"]["datetime"],
                    "file": str(dest.relative_to(raw)),
                    "href": asset["href"],
                    "bbox_wgs84": it.get("bbox"),
                }
            )
        manifest["sources"][name] = files
    write_json(raw / "manifest.json", manifest)
    print("manifest ->", raw / "manifest.json")


if __name__ == "__main__":
    main()
